// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder with inter frames (Plans/PLAN-VP9-Encoder-Inter-Frames.md). The host is a pure coordinator: it keeps
// the reference frames on the accelerator and dispatches the kernel chain; nothing but the encoded length (a scalar)
// crosses to the host.
//
// The encoder writes the full decoder's own layouts and runs the decoder's reconstruction code on them, so the reference
// it keeps is what any decoder reconstructs (see Vp9InterEncodeKernels.cs). Key frames have intra blocks only: of the steps
// below they take the setup, then Vp9IntraEncodeKernels.IntraWaveKernel (modes, levels and reconstruction, one anti-diagonal
// of blocks per launch) and Vp9LargeIntraKernels (32x32 and 64x64 blocks), the loop filter, the tiles and headers of their own.
//
//   PlanePadKernel                       tight source planes -> the source buffer (frame buffer layout)
//   Vp9MotionSearchKernels               the motion search: pyramid, full-pel MV per leaf (before the setup), then
//                                        sub-pel refinement and the merge with the neighbours' MVs (after it)
//   Vp9InterEncodeKernels.SetupKernel    mode info, grid, block table of every leaf
//   Vp9ReconKernels.InterPredictKernel   the prediction, into the new frame buffer         (the decoder's kernel)
//   Vp9InterEncodeKernels.ForwardKernel  residual, forward DCT, quantizer: levels, dq, eobs, skip
//   Vp9ReconKernels.InterResidualKernel  the residual added in place = the reconstruction   (the decoder's kernel)
//   Vp9EncoderLoopFilterGpu              the loop filter at the level closest to the source (the decoder's kernels; key frames too)
//   Vp9HeaderWriter                      the uncompressed header, after the tiles (the compressed one: Vp9ProbabilityUpdate)
//   Vp9BlockSymbols, Vp8BoolEncoderParallelGpu   the tiles: the inter modes, every block's symbols, the bool coder
//   Vp9FrameAssembleKernel               the frame, into the caller's output

using SpawnDev.Codecs.Video.Vp8;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>One encoded VP9 frame: its length in the output and whether it is a key frame (a sync sample).</summary>
public readonly record struct Vp9EncodedFrame(int Length, bool IsKeyFrame);

/// <summary>
/// VP9 encoder for a sequence of frames: a key frame, then inter frames predicted from the previous frame and two older ones, with a key
/// frame every <see cref="KeyFrameInterval"/> frames. Fixed quantizer. 8 bits a sample; 4:2:0 (profile 0), or 4:2:2, 4:4:0 and 4:4:4 (profile 1, <see cref="Chroma"/>).
/// </summary>
/// <remarks>Not thread-safe: one in-flight encode per instance; the frames of one stream go to one instance, in order.</remarks>
public sealed class Vp9EncoderGpu : IDisposable
{
    private readonly Accelerator _acc;
    private readonly Vp9KeyframeEncoderGpu _key;
    private readonly PlanePadKernel _pad;
    private readonly Vp9FrameAssembleKernel _assemble;
    private readonly Vp9FrameBuffersGpu _frames;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables, _args, _entropyArgs, _state;
    /// <summary>The compressed header: its segments, each probability's counts, the changes chosen (<see cref="Vp9ProbabilityUpdate"/>).</summary>
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _headerSegments, _probNodes, _probChoices;
    /// <summary>The decoder's own frame contexts (four saved + the current one), its compressed header reader and its
    /// backward adaptation: the probabilities the encoder codes with are by construction the decoder's.</summary>
    private readonly Vp9FrameContextsGpu _contexts;
    /// <summary>MV maps of two frames (the decoder's prev_frame_mvs layout): the one being written, the previous one.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _maps;
    private int[] _entropyArgsHost = new int[Vp9EArg.Count];
    private int _miCount, _leafCount, _mapCur, _mapInts;
    /// <summary>The previous frame of the sequence: -1 none, 0 key, 1 inter.</summary>
    private int _lastFrameType = -1;
    private readonly MemoryBuffer1D<byte, Stride1D.Dense> _compressedHeader, _uncompressedHeader;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _compressedLen, _uncompressedLen, _tileLen, _frameLen;
    private readonly StageBuffer<byte> _stageY, _stageU, _stageV, _stageOut;

    // per picture size
    private int _width = -1, _height = -1;   // what is coded of the picture
    private (int Width, int Height) _picture, _lastSize, _sizeBefore;   // the sequence's pictures; the last coded frame, and the one before it (UndoFrame)
    // with Resize: the planes as they are coded, packed; a reference as large as the frame, for the search in whole pixels
    private Vp9PlaneScalerGpu? _scaler;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _shrunk, _searchPlane;
    private ChromaSampling _allocatedChroma;
    private int _allocatedDepth = 8;
    /// <summary>Whether the loaded kernels read and write samples of two bytes.</summary>
    private bool _kernelsHigh;
    private MemoryBuffer1D<byte, Stride1D.Dense>? _src, _tile, _half, _quarter, _leafPred;
    private MemoryBuffer1D<int, Stride1D.Dense>? _mi, _sb, _dq, _scratch, _mvs, _mvsB;
    /// <summary><see cref="SmallBlocks"/>: the vectors of each 16x16 position's parts; what a position costs, as the best so far and as what is tried, then what it is best as.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _mvs8;
    private MemoryBuffer1D<long, Stride1D.Dense>? _leafCosts;
    /// <summary><see cref="SwitchableFilters"/>: the filter of each 16x16 position.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _filters;
    /// <summary><see cref="GoldenReferences"/>: the reference of each 16x16 position, and the vectors into the one that is being tried.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _refChoices, _mvsTried;
    /// <summary>For blocks with two references: every position's vector into each reference (<see cref="Vp9InterEncodeKernels.CompoundKernel"/>), how many positions have two.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _vectorsByReference, _compoundFound;
    /// <summary><see cref="IntraBlocks"/>: how many positions of an inter frame are intra blocks, how many of them by their segment, then how many on each anti-diagonal.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _intraFound;
    /// <summary><see cref="Segments"/>: how busy each 16x16 position is, then the frame's mean; what the map's coding is chosen by.</summary>
    private MemoryBuffer1D<int, Stride1D.Dense>? _activity;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _segmentCounts;
    // Loaded with the first frame that has segments
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>? _activityKernel;
    private Action<Index1D, ArrayView<int>, int> _meanActivity = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int> _segmentByActivity = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _settleSegments = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int> _placeSegments = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _segmentCoding = null!;
    private bool _mvsSet;
    private MemoryBuffer1D<short, Stride1D.Dense>? _levels;
    private int _dqStride;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int> _setup = null!;
    /// <summary>Loaded with the first inter frame that may choose references (<see cref="GoldenReferences"/>) or vectors with eighths of a pixel (<see cref="HighPrecisionVectors"/>).</summary>
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _referenceChoice;
    /// <summary>Loaded with the first frame that may have such vectors.</summary>
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _vectorFlags;
    /// <summary>Loaded with the first frame whose blocks may have two references (<see cref="CompoundPrediction"/>).</summary>
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _compoundChoice;
    /// <summary>With <see cref="JointVectors"/>: the pairs' search, and its three sets of vectors.</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _pairRefine;
    private MemoryBuffer1D<int, Stride1D.Dense>? _pairVectors;
    /// <summary>Loaded with the first inter frame that may choose filters (<see cref="SwitchableFilters"/>).</summary>
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int>? _filterChoice;
    /// <summary>Loaded with the first inter frame that may split its blocks (<see cref="SmallBlocks"/>).</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _smallRefine;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _tinyRefine;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _predict = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<int>, ArrayView<short>, ArrayView<long>, int> _forward = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _residual = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, int, int, int> _entropy = null!;
    // (the symbol counts are in the state buffer: Vp9InterEntropy.Counts)
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _modes = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<ushort>, Vp9BlockSymbolParams>? _symbols;
    private Vp8BoolEncoderParallelGpu? _boolCoder, _serialCoder;
    private MemoryBuffer1D<int, Stride1D.Dense>? _nearest, _slotCounts;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int> _downsample = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _fullPel = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        ArrayView<int>, int, int> _refine = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _chooseProbs = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _compressed = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int> _placeLength = null!;
    /// <summary>Loaded with the first inter frame that may join its blocks (<see cref="LargeBlocks"/>).</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>,
        ArrayView<long>, ArrayView<int>, int, int>? _large;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _area;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _areaSad;
    /// <summary>Where the areas' ints start in the scratch buffer.</summary>
    private int _areasAt;
    /// <summary>Where the 8x8 units' costs start in <see cref="_leafCosts"/>.</summary>
    private int _unitCostsAt;
    /// <summary>Loaded with the first inter frame that may have intra blocks (<see cref="IntraBlocks"/>).</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>>? _intraTest;
    /// <summary>Loaded with the first frame that chooses intra modes (<see cref="IntraModes"/>, <see cref="IntraBlocks"/>).</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>,
        ArrayView<long>, ArrayView<int>, int, int>? _intra;
    /// <summary>Loaded with the first frame that may join intra blocks (<see cref="LargeIntraBlocks"/>).</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>,
        ArrayView<long>, ArrayView<int>, int, int, int>? _largeIntra;
    /// <summary>Loaded with the first frame that filters (<see cref="LoopFilter"/>).</summary>
    private Vp9EncoderLoopFilterGpu? _filter;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, long, long, long, int>? _pack;
    /// <summary>Loaded with the first frame above 8 bits.</summary>
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int>? _sourceHigh;
    private Task? _kernelsLoad;

    /// <summary>
    /// The reconstructions a decoder keeps for the next frame, as frame buffers (of <see cref="FrameBuffers"/>; several can be one), and the bitstream's slots (0 to 2)
    /// they are in. Every frame's header names the slots, so references change places without a copy: a frame that becomes GOLDEN is stored where ALTREF was, and the old
    /// GOLDEN is ALTREF then.
    /// </summary>
    private readonly record struct References(int Last, int Golden, int AltRef, int LastSlot, int GoldenSlot, int AltRefSlot, int SinceGolden)
    {
        /// <summary>Before the first frame.</summary>
        public static readonly References None = All(-1);
        /// <summary>After a frame that is stored in every slot.</summary>
        public static References All(int buffer) => new(buffer, buffer, buffer, 0, 1, 2, 0);
        /// <summary>A frame buffer that none of them needs.</summary>
        public int Free
        {
            get
            {
                int free = 0;
                while (free == Last || free == Golden || free == AltRef) free++;
                return free;
            }
        }
    }
    /// <summary>Three references and the frame being coded.</summary>
    private const int FrameBuffers = 4;
    private References _refs = References.None;
    private int _sinceKey;
    /// <summary>The frame buffer with the last frame's picture: LAST, or that of a frame which did not become LAST.</summary>
    private int _current = -1;
    /// <summary>Whether the last coded frame was shown: decoders predict no vectors from a hidden frame's.</summary>
    private bool _lastShown = true;
    /// <summary>Inter frames keep what <see cref="UndoFrame"/> needs (a copy of the saved probabilities before each); off by default.</summary>
    internal bool KeepUndo { get; set; }
    // the state before the last inter frame; null: nothing to undo. The saved probabilities: Vp9FrameContextsGpu.KeepSaved
    private (References Refs, int SinceKey, int LastFrameType, bool LastShown, int MapCur, int Current, Vp9HeldDeltas HeldDeltas, (Vp9SegmentationInfo? Features, int Map) HeldSegments)? _undo;
    /// <summary>The loop filter deltas decoders hold after the last coded frame.</summary>
    private Vp9HeldDeltas _heldDeltas = Vp9HeldDeltas.Default;
    /// <summary>The segments' features decoders hold after the last coded frame, and which of the two places in the mode info buffer has their map (<see cref="SegmentMapAt"/>); null, -1: none of ours.</summary>
    private (Vp9SegmentationInfo? Features, int Map) _heldSegments = (null, -1);

    /// <summary>
    /// A key frame at least every this many frames (the first frame always is one). 0 = only when asked for
    /// (<c>forceKeyFrame</c>) or when the picture size changes.
    /// </summary>
    public int KeyFrameInterval { get; set; } = 128;

    /// <summary>
    /// Inter frames search each block's motion in the previous frame (the default). Off: every block predicts from the
    /// same position (zero motion), which is all a still picture needs.
    /// </summary>
    public bool MotionSearch { get; set; } = true;

    /// <summary>
    /// The loop filter (the default): every frame's block edges are smoothed at the level closest to the source, in what a decoder shows and
    /// in what the next frame is predicted from. Off: the frames are left as they were reconstructed.
    /// </summary>
    public bool LoopFilter { get; set; } = true;

    /// <summary>The loop filter's settings, from the next frame on (null, the default: sharpness 0, no deltas). Its level the encoder chooses for each frame.</summary>
    public Vp9FilterOptions? Filter
    {
        get => _filterOptions;
        set { value?.Check(); _filterOptions = value; }
    }
    private Vp9FilterOptions? _filterOptions;

    /// <summary>What is added to the quantizer index by kind of coefficient, from the next frame on. Lossless frames (quantizer 0) take no notice of it.</summary>
    public Vp9QuantizerDeltas QuantizerDeltas
    {
        get => _quantizerDeltas;
        set { value.Check(); _quantizerDeltas = value; }
    }
    private Vp9QuantizerDeltas _quantizerDeltas;

    /// <summary>
    /// Segments of the picture with their own quantizer, loop filter level or reference, from the next frame on (null, the default: none). A <see cref="Vp9Segments.Map"/>
    /// whose bytes change is noticed by the frame itself; frames whose map has not changed do not send it again.
    /// </summary>
    public Vp9Segments? Segments
    {
        get => _segments;
        set { value?.Check(); _segments = value; }
    }
    private Vp9Segments? _segments;
    /// <summary>Where the next frame's map starts in <see cref="Vp9Segments.Map"/>: clips with a map for each frame.</summary>
    internal int SegmentMapStart { get; set; }
    /// <summary>What the last frame's header says of segments.</summary>
    internal Vp9SegmentationInfo LastSegmentation { get; private set; } = Vp9EncoderLoopFilterGpu.NoSegments;

    /// <summary>Tests: this level (0 .. 63) instead of the one closest to the source.</summary>
    internal int? LoopFilterLevel { get; set; }
    /// <summary>The last frame's loop filter level (0: not filtered).</summary>
    internal int LastFilterLevel { get; private set; }

    /// <summary>
    /// Tests / diagnostics: the MV of every 16x16 position of the next inter frames instead of the motion search's,
    /// row-major over <c>((width + 15) / 16) x ((height + 15) / 16)</c> positions (libvpx int_mv: row in the low 16
    /// bits, col in the high, in 1/8 pixel, even components: they are coded in quarters).
    /// </summary>
    internal int[]? DebugMvs { get; set; }

    /// <summary>
    /// Inter frames' quantizer, in 1/128 of a step: a coefficient below <see cref="InterZbinQ7"/> is dropped, the rest
    /// are rounded with <see cref="InterRoundQ7"/> (64, 64 = round to nearest). What that leaves is a proposal: <see cref="Vp9EncodeCost.Levels"/> lowers a level or ends the block
    /// earlier where that costs less by <see cref="InterLambdaDivisor"/>. 80 / 64 is measured with that (2026-12-23, two real clips, 8 frames, q 40 to 180): together with intra
    /// blocks' 64 / 64 the same luma PSNR takes 2.2 and 1.1 % fewer bytes than with 100 / 48 and 80 / 48; 64 / 64 is as good on one clip and worse on the other.
    /// Without a lambda nothing is lowered, and rounding to nearest spends bits re-coding the noise of the frame before (100 / 48 took a third fewer bytes then).
    /// </summary>
    internal int InterZbinQ7 { get; set; } = 80;
    /// <summary>See <see cref="InterZbinQ7"/>.</summary>
    internal int InterRoundQ7 { get; set; } = 64;

    /// <summary>Intra blocks' quantizer, as <see cref="InterZbinQ7"/>, measured together with it.</summary>
    internal int IntraZbinQ7 { get; set; } = 64;
    /// <summary>See <see cref="IntraZbinQ7"/>.</summary>
    internal int IntraRoundQ7 { get; set; } = 64;

    /// <summary>
    /// Intra modes are chosen by squared error + bits * AC step squared over this (in the transforms' scale). libvpx's own multiplier is about 1 / 8.7 of the
    /// step squared. 16 is measured (2026-12-23, two real clips, 8 frames, q 40 to 180; with the dead zone 80 / 48 and no choice of levels): against 8 with rounding to nearest, key frames of the same luma
    /// PSNR take 2.4 and 5.3 % fewer bytes; 32 takes 1.7 % fewer on one clip and 0.6 % more on the other. With <see cref="InterLambdaDivisor"/> 8 in place of 16 the whole clips
    /// take 3.9 and 6.5 % fewer.
    /// </summary>
    internal int IntraLambdaDivisor { get; set; } = 16;

    /// <summary>
    /// Inter blocks' transform sizes, and whether a transform block's or a block's coefficients are worth their bits, by squared error + bits * AC step squared over
    /// this (in the transforms' scale). 0: no block is dropped. 8 is measured (as <see cref="IntraLambdaDivisor"/>): 1.6 and 2.2 % fewer bytes than 16 at the same
    /// luma PSNR; 4 takes 0.1 % fewer and 1.8 % more. AV1's best is 16.
    /// </summary>
    internal int InterLambdaDivisor { get; set; } = 8;

    /// <summary>
    /// Blocks choose their transform size, 4x4 to the block's own (the default). Off: the block's largest (frames with chosen intra modes and inter frames;
    /// <see cref="WalkerEntropy"/> needs that).
    /// </summary>
    internal bool TransformSizes { get; set; } = true;

    /// <summary>
    /// A 16x16 position can be four 8x8 blocks, each with a vector or intra modes of its own, where that costs less (the default). Needs a lambda
    /// (<see cref="InterLambdaDivisor"/>) in inter frames, and <see cref="IntraModes"/> in key frames; <see cref="WalkerEntropy"/> needs it off.
    /// </summary>
    internal bool SmallBlocks { get; set; } = true;

    /// <summary>
    /// A block of 8x8 can be two blocks of 8x4 or of 4x8 or four of 4x4, each with a vector or an intra mode of its own, where that costs less (the default). Needs
    /// <see cref="SmallBlocks"/>.
    /// </summary>
    internal bool TinyBlocks { get; set; } = true;

    /// <summary>
    /// A 16x16 position can also be two blocks of 16x8 or of 8x16, each with a vector or an intra mode of its own, where that costs less (the default; needs <see cref="SmallBlocks"/>),
    /// and so can areas of 32x32 and 64x64 (needs <see cref="LargeBlocks"/> or <see cref="LargeIntraBlocks"/>).
    /// </summary>
    internal bool RectangularBlocks { get; set; } = true;

    /// <summary>
    /// Inter frames code areas of 32x32 and 64x64 as one block, with the best vector of its quarters, or as two halves (<see cref="RectangularBlocks"/>), where that costs less (the
    /// default; <see cref="Vp9LargeBlockKernels"/>). Needs a lambda (<see cref="InterLambdaDivisor"/>); <see cref="WalkerEntropy"/> needs it off.
    /// </summary>
    internal bool LargeBlocks { get; set; } = true;

    /// <summary>
    /// Areas of 32x32 and 64x64 whose 16x16 positions all have intra modes (in key frames all of them) are coded as one intra block, or as two halves
    /// (<see cref="RectangularBlocks"/>), where that costs less than the quarters (the default; <see cref="Vp9LargeIntraKernels"/>). Needs <see cref="IntraModes"/> in key frames and
    /// <see cref="IntraBlocks"/> in inter frames; <see cref="WalkerEntropy"/> needs it off.
    /// </summary>
    internal bool LargeIntraBlocks { get; set; } = true;

    /// <summary>Key frames choose each block's modes among all ten (the default). Off: DC prediction only (<see cref="Vp9KeyframeEncoderGpu"/>, which has no lossless frames: those choose all the same), to compare with.</summary>
    internal bool IntraModes { get; set; } = true;

    /// <summary>
    /// The blocks of each 16x16 position of an inter frame choose their interpolation filter, regular, smooth or sharp, by what they cost with it (the default). Needs
    /// <see cref="MotionSearch"/> and <see cref="InterLambdaDivisor"/>; <see cref="WalkerEntropy"/> needs it off. Off: the regular one (EIGHTTAP) for every block.
    /// </summary>
    internal bool SwitchableFilters { get; set; } = true;

    /// <summary>
    /// The blocks of each 16x16 position of an inter frame predict from the frame before, the golden frame or the golden frame before that one (alt-ref), whichever costs less
    /// (the default): what comes back into the picture is there already. The golden frame is the key frame, then every <see cref="GoldenInterval"/>-th inter frame.
    /// Each older frame takes a motion search and a coding pass of its own. Needs <see cref="MotionSearch"/> and <see cref="InterLambdaDivisor"/>; <see cref="WalkerEntropy"/>
    /// needs it off. Off: the frame before only.
    /// </summary>
    internal bool GoldenReferences { get; set; } = true;
    /// <summary>Inter frames from one golden frame to the next. 7 is libvpx's default for VP8 in one pass; not measured here yet.</summary>
    internal int GoldenInterval { get; set; } = 7;

    /// <summary>
    /// In frames with references on both sides in time (<see cref="Vp9FrameOptions.AltRefSignBias"/>, <see cref="Vp9FrameOptions.GoldenSignBias"/>) the blocks of a 16x16
    /// position, and larger ones, can predict from the mean of two, one of each side, where that costs less (the default). VP9 allows it in no others. One coding pass for each
    /// pair (at most two). Needs what <see cref="GoldenReferences"/> needs.
    /// </summary>
    internal bool CompoundPrediction { get; set; } = true;
    /// <summary>The two vectors of such blocks are searched together, from those found in each reference alone (<see cref="Vp9MotionSearchKernels.PairRefine"/>; the default); without, they are those.</summary>
    internal bool JointVectors { get; set; } = true;
    /// <summary>The 16x16 positions of the last frame that took two references, before some of them became four blocks, parts of larger ones or intra blocks.</summary>
    internal int LastCompoundPositions { get; private set; }

    /// <summary>
    /// Vectors with eighths of a pixel (allow_high_precision_mv), where that costs less (the default); without them quarters are the finest. A stream can have them only next to
    /// short vectors, so they are tried where everything around is slower than 8 pixels a frame (<see cref="Vp9MotionSearchKernels.VectorFlagsKernel"/>). Not from quantizer
    /// <see cref="HighPrecisionLimit"/> on: what they save there is less than their bits (as libvpx has it; not measured here). One coding pass. Needs
    /// <see cref="MotionSearch"/> and <see cref="InterLambdaDivisor"/>; <see cref="WalkerEntropy"/> needs it off. Blocks with two references keep quarters.
    /// </summary>
    internal bool HighPrecisionVectors { get; set; } = true;
    private const int HighPrecisionLimit = 200;   // libvpx HIGH_PRECISION_MV_QTHRESH

    /// <summary>
    /// What the inter frames from the next one on do with the references and the probabilities, and whether they are shown. Null, the default: shown, the
    /// probabilities kept, the references by <see cref="GoldenReferences"/> (which says with options too whether blocks may use the older ones).
    /// </summary>
    internal Vp9FrameOptions? Frame { get; set; }
    private bool ChoosesReferences => GoldenReferences && MotionSearch && InterLambdaDivisor > 0 && DebugMvs == null;

    /// <summary>
    /// Inter frames have intra blocks where the picture is new and that costs less (the default). Needs <see cref="InterLambdaDivisor"/>;
    /// <see cref="WalkerEntropy"/> needs it off.
    /// </summary>
    internal bool IntraBlocks { get; set; } = true;

    /// <summary>
    /// An inter frame with intra blocks at more than this many percent of its 16x16 positions (a scene cut) is not coded: its length is 0, and the next frame is coded as if
    /// that one had never been given. The caller codes it as a key frame. 100 (the default): every inter frame is coded. Blocks that are intra blocks by their segment do not count.
    /// </summary>
    internal int MaxIntraPercent { get; set; } = 100;
    /// <summary>The last inter frame's 16x16 positions where an intra block costs less than their inter blocks (larger inter blocks can still have taken them); 0 after a key frame.</summary>
    internal int LastIntraPositions { get; private set; }

    /// <summary>
    /// Inter frames start from the standard's own probabilities and do not look at the vectors of the frame before (error_resilient_mode): where a frame can get lost, those after
    /// it can still be read. Larger files. Off, the default: each frame starts from the probabilities the frame before has left, adapted to what that one contained.
    /// </summary>
    public bool ErrorResilient { get; set; }

    /// <summary>
    /// Frames change their probabilities by their headers only, not by what they contained (frame_parallel_decoding_mode): a decoder can start with a frame as soon as it has read the
    /// header of the one before, and work on several at once. Slightly larger files. Off by default.
    /// </summary>
    public bool FrameParallel { get; set; }

    /// <summary>
    /// The colour space key frames name (BT.601 by default) of the YUV planes given: the encoder converts nothing. <see cref="Vp9ColorSpace.Srgb"/>: the planes are green, blue and
    /// red at full range, 4:4:4 (<see cref="Chroma"/>).
    /// </summary>
    public Vp9ColorSpace ColorSpace
    {
        get => _colorSpace;
        set => _colorSpace = value is >= Vp9ColorSpace.Unknown and <= Vp9ColorSpace.Bt2020 or Vp9ColorSpace.Srgb ? value
            : throw new ArgumentOutOfRangeException(nameof(value), "The colour space is one of Unknown .. Bt2020, or Srgb.");
    }
    private Vp9ColorSpace _colorSpace = Vp9ColorSpace.Bt601;

    /// <summary>
    /// How many samples the U and V planes have (4:2:0 by default). The others are profile 1 streams, which few hardware decoders and not every player show. A change starts a new
    /// sequence with a key frame.
    /// </summary>
    public ChromaSampling Chroma
    {
        get => _chroma;
        set => _chroma = value is >= ChromaSampling.Yuv420 and <= ChromaSampling.Yuv444 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }
    private ChromaSampling _chroma;
    private int SsX => _chroma.SubsamplingX();
    private int SsY => _chroma.SubsamplingY();

    /// <summary>
    /// The bits of a sample: 8 (the default), 10 or 12. Above 8 every sample of the planes has two bytes, little endian, with its value in the low bits (one above the largest
    /// counts as the largest). Such streams are profile 2, or 3 without 4:2:0. A quantizer index means about the same steps for the picture as with 8 bits from 60 on, and finer
    /// ones below. A change starts a new sequence with a key frame.
    /// </summary>
    public int BitDepth
    {
        get => _bitDepth;
        set => _bitDepth = value is 8 or 10 or 12 ? value : throw new ArgumentOutOfRangeException(nameof(value), "VP9 samples have 8, 10 or 12 bits.");
    }
    private int _bitDepth = 8;
    /// <summary>log2 of the bytes a sample has.</summary>
    private int SampleShift => _bitDepth > 8 ? 1 : 0;
    /// <summary>The bitstream's profile: 0 for 4:2:0, 1 for the others, 2 more above 8 bits.</summary>
    private static int ProfileOf(ChromaSampling chroma, int bitDepth) => (chroma == ChromaSampling.Yuv420 ? 0 : 1) + (bitDepth > 8 ? 2 : 0);

    /// <summary>The planes use all values (0 to 255 with 8 bits; key frames say so), not the studio range of 16 to 235 and 240 (four and sixteen times that with 10 and 12 bits), the default.</summary>
    public bool FullRange { get; set; }

    /// <summary>
    /// 9 to 16: only 8 / this of the next frames' width and height is coded, down to half of them (libvpx's resize_mode); 0: all of it. The pictures come in one size, and frames are predicted from
    /// those of other sizes; decoders give each in its own, players show all as large (<see cref="RenderSize"/>). The key frame of the sequence can have one too.
    /// </summary>
    internal int Resize { get; set; }

    /// <summary>The size of what is coded of a picture of <paramref name="width"/> x <paramref name="height"/> now.</summary>
    internal (int Width, int Height) CodedSize(int width, int height) => (Av1.Av1SuperResolutionGpu.CodedWidth(width, Resize), Av1.Av1SuperResolutionGpu.CodedWidth(height, Resize));

    /// <summary>The size a player is asked to show the pictures in, 1 .. 65536 each way (null, the default: as they are). Decoders give the coded size.</summary>
    public (int Width, int Height)? RenderSize
    {
        get => _renderSize;
        set
        {
            if (value is { } size && (size.Width is < 1 or > 65536 || size.Height is < 1 or > 65536))
                throw new ArgumentOutOfRangeException(nameof(value), "A render size is 1 .. 65536 each way.");
            _renderSize = value;
        }
    }
    private (int Width, int Height)? _renderSize;

    /// <summary>
    /// Every frame's header changes the probabilities for which that saves bits (the default; <see cref="Vp9ProbabilityUpdate"/>), key frames with
    /// <see cref="IntraModes"/> too. <see cref="WalkerEntropy"/> needs it off: the walker counts while it codes.
    /// </summary>
    internal bool ForwardUpdates { get; set; } = true;

    /// <summary>
    /// Code every tile's symbols with one thread (inter frames: the same symbol pass, then a serial bool coder; key frames: <see cref="Vp9FrameEntropyKernel"/>)
    /// instead of the parallel bool coder. The same bytes and the same symbol counts. Default: serial on the CPU accelerators
    /// (<see cref="Vp8BoolEncoderParallelGpu.PaysOn"/>); tests set it to run either path.
    /// </summary>
    internal bool SerialEntropy
    {
        get => _key.SerialEntropy;
        set => _key.SerialEntropy = value;
    }

    /// <summary>
    /// Tests: inter frames' tiles come from the serial walker (<see cref="Vp9InterEntropy"/>), which knows inter blocks of 16x16 with one reference only. It is
    /// what the symbol pass is checked against.
    /// </summary>
    internal bool WalkerEntropy { get; set; }

    /// <summary>
    /// Log2 of the tile columns of every frame (clamped to what the width allows; -1 = the most it allows) and of the
    /// tile rows (0..2); key and inter frames use the same grid. See <see cref="Vp9TileGrid"/>.
    /// </summary>
    internal int TileColumnsLog2
    {
        get => _key.TileColumnsLog2;
        set => _key.TileColumnsLog2 = value;
    }
    /// <summary>See <see cref="TileColumnsLog2"/>.</summary>
    internal int TileRowsLog2
    {
        get => _key.TileRowsLog2;
        set => _key.TileRowsLog2 = value;
    }

    /// <summary>An encoder on <paramref name="accelerator"/>.</summary>
    public Vp9EncoderGpu(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        _acc = accelerator ?? throw new ArgumentNullException(nameof(accelerator));
        _key = new Vp9KeyframeEncoderGpu(_acc);
        _pad = new PlanePadKernel(_acc);
        _assemble = new Vp9FrameAssembleKernel(_acc);
        _frames = new Vp9FrameBuffersGpu(_acc);
        _tables = _acc.Allocate1D(Vp9EncT.Tables);
        // the frame contexts (the defaults until a frame adapts them) are the decoder's: _contexts
        _contexts = new Vp9FrameContextsGpu(_acc);
        _args = _acc.Allocate1D<int>(Vp9MArg.Count);
        _entropyArgs = _acc.Allocate1D<int>(Vp9EArg.Count);
        _state = _acc.Allocate1D<int>(Vp9InterEntropy.StateInts);
        _segmentCounts = _acc.Allocate1D<int>(Vp9SegmentKernels.Counts);
        _compressedHeader = _acc.Allocate1D<byte>(5120);   // 2039 probabilities, at most 17 bits each when they change
        _headerSegments = _acc.Allocate1D(Vp9CompressedHeaderKernels.BuildSegments());
        _probNodes = _acc.Allocate1D(Vp9ProbabilityUpdate.BuildNodes());
        _probChoices = _acc.Allocate1D<int>(2 * Vp9Ctx.Bytes);
        _uncompressedHeader = _acc.Allocate1D<byte>(Vp9HeaderWriter.MaxBytes);
        _compressedLen = _acc.Allocate1D<long>(1);
        _uncompressedLen = _acc.Allocate1D<long>(1);
        _tileLen = _acc.Allocate1D<long>(Vp9KeyframeEncoderGpu.MaxTiles);
        _frameLen = _acc.Allocate1D<long>(1);
        _stageY = new StageBuffer<byte>(_acc);
        _stageU = new StageBuffer<byte>(_acc);
        _stageV = new StageBuffer<byte>(_acc);
        _stageOut = new StageBuffer<byte>(_acc);
    }

    /// <summary>The output bytes one encoded frame of a <paramref name="width"/> x <paramref name="height"/> picture can need.</summary>
    public static int GetMaxEncodedSize(int width, int height) => GetMaxEncodedSize(width, height, ChromaSampling.Yuv420);

    /// <summary>As <see cref="GetMaxEncodedSize(int, int)"/>, for planes with <paramref name="chroma"/> samples of <paramref name="bitDepth"/> bits.</summary>
    public static int GetMaxEncodedSize(int width, int height, ChromaSampling chroma, int bitDepth = 8) =>
        Vp9KeyframeEncoderGpu.MaxEncodedSize(width, height, MacroblockSize(chroma, bitDepth));

    /// <summary>What a macroblock can need, in samples of 8 bits (<see cref="Vp9KeyframeEncoderGpu.TileSlotStride"/>).</summary>
    private static int MacroblockSize(ChromaSampling chroma, int bitDepth) => chroma.MacroblockSamples() * bitDepth / 8;

    /// <summary>The next frame starts a new sequence (a key frame).</summary>
    public void Reset() { _refs = References.None; _undo = null; }

    private Task EnsureKernelsAsync()
    {
        if (_kernelsHigh != _bitDepth > 8)
        {
            // Samples of another size: the kernels that touch them are others. Every earlier encode ended with a wait, so nothing pending uses the filter's buffers
            _kernelsHigh = _bitDepth > 8;
            _kernelsLoad = null;
            (_smallRefine, _tinyRefine, _large, _areaSad, _intraTest, _intra, _largeIntra, _activityKernel, _pairRefine) = (null, null, null, null, null, null, null, null, null);
            _filter?.Dispose();
            _filter = null;
        }
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_acc, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        bool high = _kernelsHigh;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => _setup = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int, int>(
                Vp9InterEncodeKernels.SetupKernel),
            async () => _predict = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(
                high ? Vp9ReconKernels.InterPredictKernel<Vp9Bits16> : Vp9ReconKernels.InterPredictKernel<Vp9Bits8>),
            async () => _forward = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<long>, int>(
                high ? Vp9InterEncodeKernels.Forward<Vp9Bits16> : Vp9InterEncodeKernels.ForwardKernel),
            async () => _residual = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>>(high ? Vp9ReconKernels.InterResidualKernel<Vp9Bits16> : Vp9ReconKernels.InterResidualKernel<Vp9Bits8>),
            async () => _downsample = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int>(
                high ? Vp9MotionSearchKernels.Downsample<Vp9Bits16> : Vp9MotionSearchKernels.DownsampleKernel),
            async () => _fullPel = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
                ArrayView<int>>(high ? Vp9MotionSearchKernels.FullPel<Vp9Bits16> : Vp9MotionSearchKernels.FullPelKernel),
            async () => _refine = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
                high ? Vp9MotionSearchKernels.Refine<Vp9Bits16> : Vp9MotionSearchKernels.RefineKernel),
            async () => _chooseProbs = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(
                Vp9ProbabilityUpdate.ChooseKernel),
            async () => _compressed = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(
                Vp9ProbabilityUpdate.CompressedHeaderKernel),
            LoadEntropyAsync,
            LoadFilterAsync,
            IntraModes ? _key.BuildAssemblyPipelinesAsync : _key.BuildPipelinesAsync,
            async () => { if (IntraModes || IntraBlocks) await LoadIntraAsync(); },
            async () => { if (SmallBlocks) await LoadSmallAsync(); },
            async () => { if (SmallBlocks && TinyBlocks) await LoadTinyAsync(); },
            async () => { if (LargeBlocks) await LoadLargeAsync(); },
            async () => { if ((IntraModes || IntraBlocks) && LargeIntraBlocks) await LoadLargeIntraAsync(); },
            async () => { if (IntraBlocks) await LoadIntraTestAsync(); },
            async () => { if (SwitchableFilters) await LoadFilterChoiceAsync(); },
            async () => { if (GoldenReferences || HighPrecisionVectors) await LoadReferenceChoiceAsync(); },
            async () => { if (HighPrecisionVectors) await LoadVectorFlagsAsync(); },
            async () => { if (Segments != null) await LoadSegmentsAsync(); },
            async () =>
            {
                if (high) _sourceHigh ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int>(Vp9InterEncodeKernels.SourceHighKernel);
            },
            async () => _placeLength = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int>(
                Vp9HeaderWriter.PlaceLengthKernel),
            _contexts.LoadKernelsAsync);
    }

    private async Task LoadSmallAsync() => _smallRefine ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
        _kernelsHigh ? Vp9MotionSearchKernels.SmallRefine<Vp9Bits16> : Vp9MotionSearchKernels.SmallRefineKernel);

    private async Task LoadTinyAsync() => _tinyRefine ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(
        _kernelsHigh ? Vp9MotionSearchKernels.TinyRefine<Vp9Bits16> : Vp9MotionSearchKernels.TinyRefineKernel);

    private async Task LoadReferenceChoiceAsync() => _referenceChoice ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, int>(Vp9InterEncodeKernels.ReferenceKernel);

    private async Task LoadVectorFlagsAsync() => _vectorFlags ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
        Vp9MotionSearchKernels.VectorFlagsKernel);

    private async Task LoadCompoundAsync() => _compoundChoice ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp9InterEncodeKernels.CompoundKernel);

    private async Task LoadPairRefineAsync() => _pairRefine ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, int, int>(_kernelsHigh ? Vp9MotionSearchKernels.PairRefine<Vp9Bits16> : Vp9MotionSearchKernels.PairRefineKernel);

    private async Task LoadSegmentsAsync()
    {
        if (_activityKernel != null) return;
        Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>? activity = null;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => activity = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(
                _kernelsHigh ? Vp9SegmentKernels.Activity<Vp9Bits16> : Vp9SegmentKernels.ActivityKernel),
            async () => _meanActivity = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(Vp8InterEncodeKernels.MeanActivityKernel),
            async () => _segmentByActivity = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(Vp9SegmentKernels.ByActivityKernel),
            async () => _settleSegments = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp9SegmentKernels.SettleKernel),
            async () => _placeSegments = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int>(Vp9SegmentKernels.PlaceKernel),
            async () => _segmentCoding = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(
                Vp9SegmentKernels.CodingKernel));
        _activityKernel = activity;   // last: it says that all are loaded
    }

    /// <summary>Where segment map <paramref name="which"/> (0 or 1) is in the mode info buffer: behind the records and the grid.</summary>
    private int SegmentMapAt(int which) => _miCount * (Vp9Mi.Stride + 1) + which * _leafCount;

    /// <summary>The next frame's segment of each 16x16 position, from the caller's map or by the source's activity, to <paramref name="at"/> in the mode info buffer.</summary>
    private async Task PlaceSegmentsAsync(Vp9Segments segments, int at)
    {
        await LoadSegmentsAsync();   // loaded already, unless Segments changed since
        if (segments.Map is { } map)
        {
            if (map.Length < (long)SegmentMapStart + _leafCount) throw new ArgumentException($"The segment map has {map.Length} bytes; this picture's {_leafCount} positions of 16x16 start at {SegmentMapStart}.");
            _placeSegments(_leafCount, map, _mi!.View, SegmentMapStart, at);
        }
        else
        {
            _activityKernel!(_leafCount, _src!.View, _args.View, _activity!.View);
            _meanActivity(1, _activity.View, _leafCount);
            _segmentByActivity(_leafCount, _activity.View, _mi!.View, _leafCount, ((_width + 7) / 8 + 1) / 2, at);
        }
    }

    /// <summary>
    /// How the frame's segments are coded, once its blocks are known. <paramref name="forgotten"/>: decoders have neither features nor a map from before
    /// (vp9_setup_past_independence).
    /// </summary>
    private async Task<Vp9SegmentationInfo> CodeSegmentsAsync(Vp9SegmentationInfo features, bool forgotten)
    {
        bool held = !forgotten && _heldSegments.Map >= 0;
        int last = held ? SegmentMapAt(_heldSegments.Map) : -1;
        _segmentCounts.MemSetToZero();
        for (int phase = 0; phase < (held ? 2 : 1); phase++) _segmentCoding(_miCount, _args.View, _mi!.View, _tables.View, _segmentCounts.View, last, phase);
        int[] counts = await _segmentCounts.CopyToHostAsync();   // a few ints: the map's probabilities stand in the header
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "segment map");
        return Vp9Segments.Coding(features, counts, held) with { UpdateData = forgotten || !Vp9Segments.SameFeatures(_heldSegments.Features, features) };
    }

    private async Task LoadLargeAsync()
    {
        if (_large != null && _area != null && _areaSad != null) return;
        bool high = _kernelsHigh;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => _large ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<long>, ArrayView<int>, int, int>(
                high ? Vp9LargeBlockKernels.Large<Vp9Bits16> : Vp9LargeBlockKernels.LargeKernel),
            async () => _area ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, int, int, int, int>(Vp9LargeBlockKernels.AreaKernel),
            async () => _areaSad ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                int, int>(high ? Vp9LargeBlockKernels.Sad<Vp9Bits16> : Vp9LargeBlockKernels.SadKernel));
    }

    private async Task LoadFilterChoiceAsync() => _filterChoice ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<long>,
        ArrayView<int>, int, int>(Vp9InterEncodeKernels.FilterKernel);

    private async Task LoadIntraTestAsync() => _intraTest ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>>(
        _kernelsHigh ? Vp9IntraEncodeKernels.IntraTest<Vp9Bits16> : Vp9IntraEncodeKernels.IntraTestKernel);

    private async Task LoadIntraAsync() => _intra ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<long>, ArrayView<int>, int, int>(
        _kernelsHigh ? Vp9IntraEncodeKernels.IntraWave<Vp9Bits16> : Vp9IntraEncodeKernels.IntraWaveKernel);

    private async Task LoadLargeIntraAsync() => _largeIntra ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>,
        ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<short>, ArrayView<long>, ArrayView<int>, int, int, int>(
        _kernelsHigh ? Vp9LargeIntraKernels.LargeIntra<Vp9Bits16> : Vp9LargeIntraKernels.LargeIntraKernel);

    /// <summary>The loop filter's kernels, unless they are loaded or not needed.</summary>
    private async Task LoadFilterAsync()
    {
        if (LoopFilter) _filter ??= await Vp9EncoderLoopFilterGpu.CreateAsync(_acc, _kernelsHigh);
    }

    /// <summary>
    /// The loop filter on the reconstruction in frame buffer <paramref name="cur"/>, against the source planes in <c>_src</c>, to <see cref="LastFilterLevel"/>.
    /// <c>_scratch</c> holds the masks: the reconstruction's launches are done with it. <paramref name="plainKey"/>: a key frame whose blocks are not in the mode info yet.
    /// </summary>
    private async Task FilterAsync(int cur, Vp9PlaneLayout layout, int baseQIndex, bool key, Vp9SegmentationInfo segmentation, bool plainKey = false)
    {
        await LoadFilterAsync();   // loaded already, unless LoopFilter changed since
        int miCols = (layout.Width + 7) >> 3, miRows = (layout.Height + 7) >> 3;
        if (plainKey) _filter!.KeyModes(_mi!.View, miCols, miRows);
        long superblocks = (long)((miCols + 7) >> 3) * ((miRows + 7) >> 3);
        var masks = _scratch!.View.AsContiguous().SubView(0, superblocks * Vp9Lpf.SuperblockWords).Cast<uint>();
        LastFilterLevel = await _filter!.FilterAsync(_frames.Pool, _frames.Offset(cur), _src!.View, layout, _mi!.View, miCols, miRows, masks,
            baseQIndex, key, LoopFilterLevel, FilterInfo(0), segmentation);
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "loop filter");
    }

    /// <summary>What a frame filtered at <paramref name="level"/> says of its loop filter.</summary>
    private Vp9LoopFilterInfo FilterInfo(int level) => (LoopFilter ? Filter ?? DefaultFilter : DefaultFilter).Info(level);
    private static readonly Vp9FilterOptions DefaultFilter = new();

    /// <summary>The source planes in the source buffer (a frame buffer's layout), zero padded.</summary>
    private void PadSource(ArrayView1D<byte, Stride1D.Dense> yPlane, ArrayView1D<byte, Stride1D.Dense> uPlane, ArrayView1D<byte, Stride1D.Dense> vPlane,
        Vp9PlaneLayout layout)
    {
        var src = _src!.View;
        int width = layout.Width, height = layout.Height, uvWidth = layout.UvCropWidth, uvHeight = layout.UvCropHeight;
        if (layout.SampleShift != 0)
        {
            int largest = (1 << layout.BitDepth) - 1;
            _sourceHigh!(layout.YStride * layout.YRows, yPlane, src, width, height, layout.YStride, 0, largest);
            _sourceHigh(layout.UvStride * layout.UvRows, uPlane, src, uvWidth, uvHeight, layout.UvStride, checked((int)layout.UOffset), largest);
            _sourceHigh(layout.UvStride * layout.UvRows, vPlane, src, uvWidth, uvHeight, layout.UvStride, checked((int)layout.VOffset), largest);
            return;
        }
        long yBytes = layout.UOffset, uvBytes = layout.VOffset - layout.UOffset;
        _pad.Run(yPlane, 0, width, width, height, src.SubView(0, yBytes), layout.YStride, layout.YRows);
        _pad.Run(uPlane, 0, uvWidth, uvWidth, uvHeight, src.SubView(layout.UOffset, uvBytes), layout.UvStride, layout.UvRows);
        _pad.Run(vPlane, 0, uvWidth, uvWidth, uvHeight, src.SubView(layout.VOffset, uvBytes), layout.UvStride, layout.UvRows);
    }

    /// <summary>The kernels of the entropy coder this accelerator uses (<see cref="SerialEntropy"/>), unless they are loaded.</summary>
    private async Task LoadEntropyAsync()
    {
        if (WalkerEntropy && _entropy == null)
            await KernelLoadBatch.TogetherAsync(_acc,
                async () => _entropy = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<short>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<ushort>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp9InterEntropy.StepKernel));
        if (SerialEntropy) _serialCoder ??= new Vp8BoolEncoderParallelGpu(_acc, 1 << 22, Vp8BoolEncoderParallelGpu.DefaultBlockBytes, serial: true);
        else _boolCoder ??= new Vp8BoolEncoderParallelGpu(_acc);
        if (_symbols != null) return;
        await KernelLoadBatch.TogetherAsync(_acc,
            (SerialEntropy ? _serialCoder! : _boolCoder!).BuildPipelinesAsync,
            async () => _modes = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, int>(Vp9BlockSymbols.ModeKernel),
            async () => _symbols = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<ushort>,
                Vp9BlockSymbolParams>(Vp9BlockSymbols.SymbolsKernel));
    }

    /// <summary>
    /// The per-size buffers. Called at the start of an encode (every earlier one has ended with a wait, so replacing a
    /// buffer cannot free memory a pending launch reads). A new size of the <paramref name="picture"/> starts a new sequence; another part of it that is coded does not.
    /// </summary>
    private void EnsureBuffers(int width, int height, (int Width, int Height) picture)
    {
        bool goesOn = picture == _picture && _chroma == _allocatedChroma && _bitDepth == _allocatedDepth;
        if (width == _width && height == _height && goesOn) return;
        if (((width + 7) >> 3) > Vp9InterEntropy.MaxMiCols)
            throw new NotSupportedException($"VP9 encode: pictures wider than {Vp9InterEntropy.MaxMiCols * 8} pixels are not supported.");
        _src?.Dispose(); _tile?.Dispose(); _mi?.Dispose(); _sb?.Dispose(); _dq?.Dispose(); _scratch?.Dispose(); _levels?.Dispose(); _mvs?.Dispose();
        _mvsB?.Dispose(); _mvs8?.Dispose(); _leafCosts?.Dispose(); _intraFound?.Dispose(); _activity?.Dispose(); _filters?.Dispose(); _refChoices?.Dispose(); _mvsTried?.Dispose(); _vectorsByReference?.Dispose(); _compoundFound?.Dispose(); _half?.Dispose(); _quarter?.Dispose(); _leafPred?.Dispose(); _nearest?.Dispose(); _slotCounts?.Dispose();
        _shrunk?.Dispose(); _searchPlane?.Dispose();
        _shrunk = _searchPlane = null;
        _width = width;
        _height = height;
        _picture = picture;
        _allocatedChroma = _chroma;
        _allocatedDepth = _bitDepth;
        int ssX = SsX, ssY = SsY, chromaCoefs = 4096 >> (ssX + ssY);
        _heldSegments = (null, -1);
        var layout = Vp9PlaneLayout.For(width, height, ssX, ssY, _bitDepth);
        int shift = layout.SampleShift;
        int miCols = (width + 7) >> 3, miRows = (height + 7) >> 3;
        int sbCols = (miCols + 7) >> 3, sbRows = (miRows + 7) >> 3, sbCount = sbCols * sbRows;
        int miCount = miCols * miRows;
        _miCount = miCount;
        if (!goesOn)
        {
            _refs = References.None;
            for (int i = 0; i < FrameBuffers; i++) _frames.Ensure(i, picture.Width, picture.Height, ssX, ssY, _bitDepth);
            // the vectors of two frames, of any size: one is taken back, and the next has the size of the one before it
            _mapInts = ((picture.Width + 7) >> 3) * ((picture.Height + 7) >> 3) * Vp9PLayout.MvStride;
            _maps?.Dispose();
            _maps = _acc.Allocate1D<int>(2L * _mapInts);
            _maps.MemSetToZero();
            _mapCur = 0;
        }
        _dqStride = 4096 + 2 * chromaCoefs;   // per superblock: 4096 luma, 1024 per chroma plane with 4:2:0
        _src = _acc.Allocate1D<byte>(layout.Bytes << shift);
        int leafCount = _leafCount = ((miCols + 1) >> 1) * ((miRows + 1) >> 1);
        _mi = _acc.Allocate1D<int>((long)miCount * (Vp9Mi.Stride + 1) + 2L * leafCount + 2L * sbCount);   // the records, the grid, two segment maps (SegmentMapAt), the vector flags
        _sb = _acc.Allocate1D<int>((long)sbCount * Vp9PLayout.SbStride);
        _dq = _acc.Allocate1D<int>((long)sbCount * _dqStride);
        _levels = _acc.Allocate1D<short>((long)sbCount * _dqStride);
        // the decoder kernels' scratch: per prediction unit, per inter transform block (Vp9RArg.ResidualScratchAt); the intra wave's: per thread;
        // the 8x8 units' vector search: per unit; the large blocks: per 32x32 area; the large intra blocks: per thread
        long predUnits = PredUnits(sbCols, sbRows);
        long intraThreads = Math.Min((miCols + 1) >> 1, (miRows + 1) >> 1);
        long largeIntraInts = Math.Max(DiagonalUnits(miCols, miRows, 2) * (long)Vp9LargeIntraKernels.ThreadInts(2, ssX, ssY), DiagonalUnits(miCols, miRows, 3) * (long)Vp9LargeIntraKernels.ThreadInts(3, ssX, ssY));
        // and after all that what the areas of 32x32 and 64x64 are
        int areas = Vp9LargeBlockKernels.Areas(miCols, miRows, 2) + Vp9LargeBlockKernels.Areas(miCols, miRows, 3);
        _areasAt = checked((int)Math.Max(Math.Max(predUnits * Vp9InterPred.RegionScratchInts, ((long)sbCount * _dqStride >> 2) * 5),
            Math.Max(Math.Max(intraThreads * Vp9IntraEncodeKernels.ThreadInts, largeIntraInts), Math.Max((long)miCount * Vp9InterPred.ScratchInts, (long)Vp9LargeBlockKernels.Areas(miCols, miRows, 2) * Vp9LargeBlockKernels.ThreadInts))));
        _scratch = _acc.Allocate1D<int>(_areasAt + (long)areas * Vp9LargeBlockKernels.AreaInts + (long)leafCount * Vp9LargeBlockKernels.PositionInts);
        _tile = null;   // one slot per tile, allocated per frame for its grid (EncodeBlocksAsync)
        _mvs = _acc.Allocate1D<int>(leafCount);
        _mvs.MemSetToZero();
        _mvsSet = false;
        // the motion search: the luma pyramid (source then reference, tightly packed, per level), a second MV buffer
        // (each refinement pass reads one and writes the other), one 16x16 block of prediction per leaf
        int halfW = (width + 1) >> 1, halfH = (height + 1) >> 1;
        _mvsB = _acc.Allocate1D<int>(leafCount);
        _mvs8 = _acc.Allocate1D<int>(8L * miCount);   // of three kinds of parts, then the units' own parts (Vp9InterEncodeKernels.TinyAt)
        _unitCostsAt = 3 * leafCount + areas;
        _leafCosts = _acc.Allocate1D<long>(_unitCostsAt + 2L * miCount);
        _filters = _acc.Allocate1D<int>(leafCount);
        _refChoices = _acc.Allocate1D<int>(2L * leafCount);   // the references, then the vectors into second ones
        _vectorsByReference = _acc.Allocate1D<int>(3L * leafCount);
        _compoundFound = _acc.Allocate1D<int>(1);
        _pairVectors?.Dispose();
        _pairVectors = null;
        _mvsTried = _acc.Allocate1D<int>(leafCount);
        _intraFound = _acc.Allocate1D<int>(1L + ((miCols + 1) >> 1) + ((miRows + 1) >> 1));
        _activity = _acc.Allocate1D<int>(leafCount + 1L);
        _half = _acc.Allocate1D<byte>(2L * halfW * halfH << shift);
        _quarter = _acc.Allocate1D<byte>(2L * ((halfW + 1) >> 1) * ((halfH + 1) >> 1) << shift);
        _leafPred = _acc.Allocate1D<byte>(4L * leafCount * Vp9MotionSearchKernels.LeafBytes << shift);   // a block for each candidate of the areas' search
        // the symbol passes: each block's NEARESTMV (at its mode info record; then those into second references) and each 8x8 position's symbol count
        _nearest = _acc.Allocate1D<int>(2L * miCount);
        _slotCounts = _acc.Allocate1D<int>((long)sbCount * Vp9BlockSymbols.SlotsPerSuperblock);

        // the entropy pass's arguments depend only on the size
        var e = _entropyArgsHost = new int[Vp9EArg.Count];
        e[Vp9PArg.MiCols] = miCols;
        e[Vp9PArg.MiRows] = miRows;
        e[Vp9PArg.SbCols] = sbCols;
        e[Vp9PArg.GridOffset] = miCount * Vp9Mi.Stride;
        e[Vp9PArg.DqStride] = _dqStride;
        e[Vp9PArg.DqU] = 4096;
        e[Vp9PArg.DqV] = 4096 + chromaCoefs;
        e[Vp9PArg.SsX] = ssX;
        e[Vp9PArg.SsY] = ssY;
        e[Vp9PArg.BitDepth] = _bitDepth;
        Vp9EArg.BuildTokens(e, Vp9T.MvClassTree, Vp9EArg.ClassTok);
        _entropyArgs.View.CopyFromCPU(e);   // frame metadata scalars
    }

    /// <summary>The most blocks of 8 &lt;&lt; <paramref name="log2"/> pixels on one anti-diagonal of the picture.</summary>
    private static int DiagonalUnits(int miCols, int miRows, int log2) => Math.Min(((miCols - 1) >> log2) + 1, ((miRows - 1) >> log2) + 1);


    private int PredUnits(int sbCols, int sbRows) => sbCols * 16 * (sbRows * 16) + 2 * ((sbCols * 16) >> SsX) * ((sbRows * 16) >> SsY);

    /// <summary>
    /// Encode the next frame of the sequence from tightly packed planes (4:2:0 and a byte a sample, or as <see cref="Chroma"/> and <see cref="BitDepth"/> say) that are already on the accelerator:
    /// a key frame when it is the first, when <paramref name="forceKeyFrame"/> is set, when the size changed or after
    /// <see cref="KeyFrameInterval"/> frames; else an inter frame predicted from the previous frame. The frame is
    /// assembled straight into <paramref name="output"/> (at least <see cref="GetMaxEncodedSize(int, int, ChromaSampling, int)"/> bytes); only its
    /// length crosses to the host. <paramref name="baseQIndex"/>: the frame's quantizer, 1 (finest) .. 255, or 0: a lossless frame, whose
    /// decoded planes are the given ones, every sample.
    /// </summary>
    public async Task<Vp9EncodedFrame> EncodeFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> yPlane, ArrayView1D<byte, Stride1D.Dense> uPlane, ArrayView1D<byte, Stride1D.Dense> vPlane,
        int width, int height, ArrayView1D<byte, Stride1D.Dense> output, int baseQIndex = 30, bool forceKeyFrame = false)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if (baseQIndex is < 0 or > 255) throw new ArgumentOutOfRangeException(nameof(baseQIndex), "baseQIndex must be in [0, 255].");
        int uvWidth = (width + SsX) >> SsX, uvHeight = (height + SsY) >> SsY, most = GetMaxEncodedSize(width, height, _chroma, _bitDepth);
        if (ColorSpace == Vp9ColorSpace.Srgb && _chroma != ChromaSampling.Yuv444) throw new InvalidOperationException("sRGB planes (green, blue, red) are 4:4:4: Chroma must be Yuv444.");
        long yLength = (long)width * height << SampleShift, uvLength = (long)uvWidth * uvHeight << SampleShift;
        if (yPlane.Length < yLength) throw new ArgumentException("yPlane too short.", nameof(yPlane));
        if (uPlane.Length < uvLength) throw new ArgumentException("uPlane too short.", nameof(uPlane));
        if (vPlane.Length < uvLength) throw new ArgumentException("vPlane too short.", nameof(vPlane));
        if (output.Length < most)
            throw new ArgumentException($"output must be at least GetMaxEncodedSize({width}, {height}, {_chroma}, {_bitDepth}) = {most} bytes.", nameof(output));

        await EnsureKernelsAsync();
        if (Resize is not 0 and (<= Av1.Av1SuperResolutionGpu.Eighths or > Av1.Av1SuperResolutionGpu.Most)) throw new ArgumentOutOfRangeException(nameof(Resize), "8/9 to 8/16 of the width and height can be coded.");
        var coded = CodedSize(width, height);
        EnsureBuffers(coded.Width, coded.Height, (width, height));
        if (coded != (width, height)) (yPlane, uPlane, vPlane) = await ShrinkAsync(yPlane, uPlane, vPlane);
        (width, height) = coded;
        var layout = Vp9PlaneLayout.For(width, height, SsX, SsY, _bitDepth);
        long yBytes = (long)layout.YStride * layout.YRows, uvBytes = (long)layout.UvStride * layout.UvRows;
        var options = Frame;
        bool hidden = options is { Show: false };
        bool key = _refs.Last < 0 || forceKeyFrame || (KeyFrameInterval > 0 && _sinceKey >= KeyFrameInterval && !hidden);
        if (key && hidden) throw new InvalidOperationException("A hidden frame is no key frame: it needs a frame before it, of the same size.");
        if (options is { IntraOnly: true } && !hidden && !key) throw new InvalidOperationException("An intra-only frame is a hidden frame (Show = false).");
        if (options is { IntraOnly: true } && !key && ProfileOf(_chroma, _bitDepth) == 0 && (ColorSpace != Vp9ColorSpace.Bt601 || FullRange))
            throw new InvalidOperationException("With 4:2:0 and 8 bits an intra-only frame means BT.601 in the studio range, by the standard: decoders would show it and all pictures up to the next key frame in other colours than those before.");
        int cur = _refs.Free;
        _frames.Ensure(cur, width, height, SsX, SsY, _bitDepth);
        var next = References.All(cur);
        long curBase = _frames.Offset(cur);
        int length;
        _undo = null;
        LastFilterLevel = 0;
        LastIntraPositions = 0;
        LastCompoundPositions = 0;
        // the plain key frames have none of these
        bool plain = !IntraModes && baseQIndex > 0 && Filter is not { HasDeltas: true } && QuantizerDeltas == default && !FrameParallel && ColorSpace == Vp9ColorSpace.Bt601 && !FullRange && RenderSize == null
            && Segments == null && _chroma == ChromaSampling.Yuv420 && _bitDepth == 8;
        if (key && !plain)
        {
            length = await EncodeBlocksAsync(yPlane, uPlane, vPlane, width, height, output, baseQIndex, layout, cur, intra: true, stored: 0, options: null);
            _sinceKey = 1;
        }
        else if (key)
        {
            if (LoopFilter) PadSource(yPlane, uPlane, vPlane, layout);
            // the key frame's reconstruction goes straight into frame buffer cur (same plane geometry)
            length = await _key.EncodeKeyFrameIntoAsync(yPlane, uPlane, vPlane, width, height, output, baseQIndex,
                _frames.Pool.SubView(curBase, yBytes), _frames.Pool.SubView(curBase + layout.UOffset, uvBytes),
                _frames.Pool.SubView(curBase + layout.VOffset, uvBytes),
                LoopFilter ? async () =>
                {
                    await FilterAsync(cur, layout, baseQIndex, key: true, Vp9EncoderLoopFilterGpu.NoSegments, plainKey: true);
                    return LastFilterLevel | (FilterInfo(0).Sharpness << 6);
                } : null);
            _sinceKey = 1;
            _heldDeltas = Vp9HeldDeltas.Default;
            _heldSegments = (null, -1);
            LastSegmentation = Vp9EncoderLoopFilterGpu.NoSegments;
            // A key frame resets every saved context to the defaults. Its header has refresh_frame_context = 0, so
            // what a decoder adapts from the key frame's symbols is not saved: the next frame starts from the defaults.
            _contexts.BeginFrame(FrameInfo(intra: true));
            (_lastFrameType, _lastShown, _lastSize) = (0, true, (width, height));
        }
        else
        {
            (References, int, int, bool, int, int, Vp9HeldDeltas, (Vp9SegmentationInfo?, int))? before =
                KeepUndo ? (_refs, _sinceKey, _lastFrameType, _lastShown, _mapCur, _current, _heldDeltas, _heldSegments) : null;
            if (KeepUndo) _contexts.KeepSaved();
            _sizeBefore = _lastSize;
            int stored = 0xFF;   // the bitstream's slots; without a choice every one of them gets the frame
            if (options != null)
            {
                stored = (options.RefreshLast ? 1 << _refs.LastSlot : 0) | (options.RefreshGolden ? 1 << _refs.GoldenSlot : 0) | (options.RefreshAltRef ? 1 << _refs.AltRefSlot : 0);
                next = _refs with
                {
                    Last = options.RefreshLast ? cur : _refs.Last,
                    Golden = options.RefreshGolden ? cur : _refs.Golden,
                    AltRef = options.RefreshAltRef ? cur : _refs.AltRef,
                    SinceGolden = options.RefreshGolden ? 0 : _refs.SinceGolden + (hidden ? 0 : 1),
                };
            }
            else if (ChoosesReferences)
            {
                bool becomesGolden = _refs.SinceGolden + 1 >= GoldenInterval;
                stored = (1 << _refs.LastSlot) | (becomesGolden ? 1 << _refs.AltRefSlot : 0);
                next = becomesGolden
                    ? _refs with { Last = cur, Golden = cur, AltRef = _refs.Golden, GoldenSlot = _refs.AltRefSlot, AltRefSlot = _refs.GoldenSlot, SinceGolden = 0 }
                    : _refs with { Last = cur, SinceGolden = _refs.SinceGolden + 1 };
            }
            length = await EncodeBlocksAsync(yPlane, uPlane, vPlane, width, height, output, baseQIndex, layout, cur, intra: options is { IntraOnly: true }, stored, options);
            if (length == 0) return new Vp9EncodedFrame(0, false);   // a scene cut (MaxIntraPercent): the references and the saved probabilities are as they were
            if (!hidden) _sinceKey++;
            _undo = before;
        }
        _refs = next;
        _current = cur;
        return new Vp9EncodedFrame(length, key);
    }

    /// <summary>The picture's planes in the size that is coded (<see cref="Resize"/>).</summary>
    private async Task<(ArrayView1D<byte, Stride1D.Dense> Y, ArrayView1D<byte, Stride1D.Dense> U, ArrayView1D<byte, Stride1D.Dense> V)> ShrinkAsync(
        ArrayView1D<byte, Stride1D.Dense> yPlane, ArrayView1D<byte, Stride1D.Dense> uPlane, ArrayView1D<byte, Stride1D.Dense> vPlane)
    {
        await LoadScalerAsync();
        int ssX = SsX, ssY = SsY, fromW = (_picture.Width + ssX) >> ssX, fromH = (_picture.Height + ssY) >> ssY, toW = (_width + ssX) >> ssX, toH = (_height + ssY) >> ssY;
        // each plane where a view can begin on WebGPU
        long luma = ((long)_width * _height + 255) & ~255L, chroma = ((long)toW * toH + 255) & ~255L;
        _shrunk ??= _acc.Allocate1D<byte>((luma + 2 * chroma) << SampleShift);
        ArrayView1D<byte, Stride1D.Dense> Plane(ArrayView1D<byte, Stride1D.Dense> from, int width, int height, long at, int w, int h)
        {
            var to = _shrunk.View.SubView(at << SampleShift, (long)w * h << SampleShift);
            _scaler!.Plane(from, 0, width, width, height, to, 0, w, w, h, _bitDepth);
            return to;
        }
        return (Plane(yPlane, _picture.Width, _picture.Height, 0, _width, _height), Plane(uPlane, fromW, fromH, luma, toW, toH), Plane(vPlane, fromW, fromH, luma + chroma, toW, toH));
    }

    private async Task LoadScalerAsync()
    {
        _scaler ??= new Vp9PlaneScalerGpu(_acc);
        await _scaler.LoadAsync();
        _scaler.Room(checked(_picture.Width * _picture.Height));
    }

    /// <summary>
    /// The next frame shows the last one again: a frame of one byte (two in profile 3), to <paramref name="output"/>. The frame after it is predicted as if this one were not there.
    /// </summary>
    public Vp9EncodedFrame EncodeRepeatFrame(ArrayView1D<byte, Stride1D.Dense> output) => ShowReference(Vp9Reference.Last, output);

    /// <summary>
    /// The next frame shows a reference as it is: a frame of one byte, two in profile 3 (show_existing_frame), to <paramref name="output"/>. That reference is LAST from then on, as the
    /// picture before the next one, and LAST takes its place. The way to show a hidden frame (<see cref="Vp9FrameOptions.Show"/>) when its time has come.
    /// </summary>
    internal Vp9EncodedFrame ShowReference(Vp9Reference reference, ArrayView1D<byte, Stride1D.Dense> output)
    {
        if (_refs.Last < 0) throw new InvalidOperationException("No frame has been encoded: there is nothing to show again.");
        int slot = reference switch { Vp9Reference.Golden => _refs.GoldenSlot, Vp9Reference.AltRef => _refs.AltRefSlot, _ => _refs.LastSlot };
        // frame_marker 2 (2 bits), the profile's low bit and its high one, in profile 3 a zero, show_existing_frame, frame_to_show_map_idx (3)
        int profile = ProfileOf(_allocatedChroma, _allocatedDepth), start = 0b1000 | (profile & 1) << 1 | profile >> 1;
        byte[] frame = profile == 3 ? new[] { (byte)(start << 4 | 0b0100 | slot >> 1), (byte)(slot << 7) } : new[] { (byte)(start << 4 | 0b1000 | slot) };
        DeviceTransfer.Upload(output, frame);
        _refs = reference switch
        {
            Vp9Reference.Golden => _refs with { Last = _refs.Golden, LastSlot = _refs.GoldenSlot, Golden = _refs.Last, GoldenSlot = _refs.LastSlot },
            Vp9Reference.AltRef => _refs with { Last = _refs.AltRef, LastSlot = _refs.AltRefSlot, AltRef = _refs.Last, AltRefSlot = _refs.LastSlot },
            _ => _refs,
        };
        _current = _refs.Last;
        _sinceKey++;
        _undo = null;
        return new Vp9EncodedFrame(frame.Length, false);
    }

    /// <summary>
    /// Forgets the last inter frame (<see cref="KeepUndo"/>): the next one is coded from the references, the vectors and the probabilities that one was
    /// coded from. Once per frame; not for a key frame, which can be coded again as it is.
    /// </summary>
    internal void UndoFrame()
    {
        if (_undo is not { } undo) throw new InvalidOperationException("No inter frame to undo (KeepUndo).");
        _undo = null;
        _lastSize = _sizeBefore;
        (_refs, _sinceKey, _lastFrameType, _lastShown, _mapCur, _current, _heldDeltas, _heldSegments) = undo;   // the undone frame's segment map is in the other place
        _contexts.RestoreSaved();
    }

    /// <summary>
    /// A frame from the encoder's block layouts: an inter frame, or (<paramref name="intra"/>) a key frame or an intra-only one, with chosen intra modes.
    /// 0: see <see cref="MaxIntraPercent"/>. <paramref name="stored"/>: the slots a frame that is no key frame is stored in, a bit each. <paramref name="options"/>: what
    /// else it does (<see cref="Frame"/>; null for a key frame).
    /// </summary>
    private async Task<int> EncodeBlocksAsync(
        ArrayView1D<byte, Stride1D.Dense> yPlane, ArrayView1D<byte, Stride1D.Dense> uPlane, ArrayView1D<byte, Stride1D.Dense> vPlane,
        int width, int height, ArrayView1D<byte, Stride1D.Dense> output, int baseQIndex, Vp9PlaneLayout layout, int cur, bool intra, int stored,
        Vp9FrameOptions? options)
    {
        if (WalkerEntropy && (TransformSizes || SmallBlocks || LargeBlocks || LargeIntraBlocks || IntraBlocks || SwitchableFilters || GoldenReferences || HighPrecisionVectors))
            throw new InvalidOperationException("WalkerEntropy codes one block, transform size, filter and reference per position: TransformSizes, SmallBlocks, LargeBlocks, LargeIntraBlocks, IntraBlocks, SwitchableFilters, GoldenReferences and HighPrecisionVectors must be off.");
        // Quantizer 0: the Walsh-Hadamard transform with exact levels, 4x4 only, no loop filter. The frames' choices then compare bits alone.
        bool lossless = baseQIndex == 0, txSelect = TransformSizes && !lossless;
        if (WalkerEntropy && lossless) throw new InvalidOperationException("WalkerEntropy knows one transform size per block size: no lossless frames (quantizer 0).");
        if (WalkerEntropy && (_chroma != ChromaSampling.Yuv420 || _bitDepth != 8)) throw new InvalidOperationException("WalkerEntropy knows 4:2:0 planes of 8 bits only.");
        if (WalkerEntropy && Segments != null) throw new InvalidOperationException("WalkerEntropy knows no segments: Segments must be null.");
        if (WalkerEntropy && ForwardUpdates) throw new InvalidOperationException("WalkerEntropy counts the symbols while it codes them: ForwardUpdates must be off.");
        int miCols = (width + 7) >> 3, miRows = (height + 7) >> 3;
        int sbCols = (miCols + 7) >> 3, sbRows = (miRows + 7) >> 3;
        var src = _src!.View;

        // the tile grid (key and inter frames share it) and one output slot per tile
        var grid = Vp9TileGrid.For(width, height, TileColumnsLog2, TileRowsLog2);
        int tileStride = Vp9KeyframeEncoderGpu.TileSlotStride(grid, MacroblockSize(_chroma, _bitDepth));
        if (_tile == null || _tile.Length < (long)tileStride * grid.Count)
        {
            _tile?.Dispose();   // every earlier encode ended with a wait: nothing pending reads it
            _tile = _acc.Allocate1D<byte>((long)tileStride * grid.Count);
        }

        // the bool encoders' carry reaches back into bytes already written: their targets start at zero
        _compressedHeader.View.MemSetToZero();
        _tile.View.MemSetToZero();
        _compressedLen.View.MemSetToZero();
        _uncompressedLen.View.MemSetToZero();
        _tileLen.View.MemSetToZero();
        _frameLen.View.MemSetToZero();
        _state.View.MemSetToZero();   // the entropy walk and every context start at zero

        PadSource(yPlane, uPlane, vPlane, layout);
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "clear + pad");

        // the decoder's reconstruction arguments (Vp9DecodePipeline.Reconstruct) + the encoder's
        var a = new int[Vp9MArg.Count];
        a[Vp9RArg.MiCols] = miCols;
        a[Vp9RArg.MiRows] = miRows;
        a[Vp9RArg.SsX] = layout.SsX;
        a[Vp9RArg.SsY] = layout.SsY;
        a[Vp9RArg.BitDepth] = _bitDepth;
        a[Vp9RArg.SbCols] = sbCols;
        a[Vp9RArg.GridOffset] = miCols * miRows * Vp9Mi.Stride;
        a[Vp9RArg.DqStride] = _dqStride;
        a[Vp9RArg.DqU] = 4096;
        a[Vp9RArg.DqV] = 4096 + (4096 >> (layout.SsX + layout.SsY));
        a[Vp9RArg.Log2TileCols] = grid.Log2Cols;
        a[Vp9RArg.Lossless] = lossless ? 1 : 0;
        long curBase = _frames.Offset(cur);
        int[] held = { _refs.Last, _refs.Golden, _refs.AltRef };   // frame buffers
        var from = System.Array.ConvertAll(held, r => intra ? layout : _frames.Layout(r));   // a reference can have another size
        for (int p = 0; p < 3; p++)
        {
            a[Vp9RArg.Cur + p * 4] = checked((int)(curBase + layout.PlaneOffset(p)));
            a[Vp9RArg.Cur + p * 4 + 1] = layout.Stride(p);
            a[Vp9RArg.Cur + p * 4 + 2] = p == 0 ? layout.AlignedWidth : layout.UvAlignedWidth;
            a[Vp9RArg.Cur + p * 4 + 3] = p == 0 ? layout.AlignedHeight : layout.UvAlignedHeight;
            a[Vp9IArg.SrcY + p] = checked((int)layout.PlaneOffset(p));
            for (int r = 0; r < 3 && !intra; r++)   // LAST, GOLDEN, ALTREF; an intra frame reads none
            {
                int at = Vp9RArg.Ref + (r * 3 + p) * 4;
                a[at] = checked((int)(_frames.Offset(held[r]) + from[r].PlaneOffset(p)));
                a[at + 1] = from[r].Stride(p);
                a[at + 2] = from[r].CropWidth(p);
                a[at + 3] = from[r].CropHeight(p);
            }
        }
        for (int r = 0; r < 3; r++)
        {
            var sf = Vp9InterPred.SetupScaleFactors(from[r].Width, from[r].Height, width, height);
            if (!Vp9InterPred.IsValidScale(sf.XScaleFp, sf.YScaleFp)) throw new InvalidOperationException("A frame can have half of the width and height of its references at least.");
            a[Vp9RArg.Scale + r * 4] = sf.XScaleFp;
            a[Vp9RArg.Scale + r * 4 + 1] = sf.YScaleFp;
            a[Vp9RArg.Scale + r * 4 + 2] = sf.XStepQ4;
            a[Vp9RArg.Scale + r * 4 + 3] = sf.YStepQ4;
        }
        // Every segment's quantizer, what a bit is worth with it, and what it decides for its blocks. Without segments every block is in the first one, which has the frame's
        var deltas = lossless ? default : QuantizerDeltas;
        var segments = Segments;
        var segmentation = segments?.Features(baseQIndex, intra, _bitDepth) ?? Vp9EncoderLoopFilterGpu.NoSegments;
        bool forgotten = intra || ErrorResilient;   // decoders start such frames without segments
        bool still = false, givenIntra = false, givenOlder = false;
        for (int s = 0; s < Vp9Segments.Count; s++)
        {
            int at = Vp9IArg.Segments + s * Vp9IArg.SegmentStride, q = Vp9Segments.QuantizerIndex(segmentation, s, baseQIndex), step = Vp9Dequantizer.AcQuant(q, 0, _bitDepth);
            a[at + Vp9IArg.YDc] = Vp9Dequantizer.DcQuant(q, deltas.YDc, _bitDepth);
            a[at + Vp9IArg.YAc] = step;
            a[at + Vp9IArg.UvDc] = Vp9Dequantizer.DcQuant(q, deltas.UvDc, _bitDepth);
            a[at + Vp9IArg.UvAc] = Vp9Dequantizer.AcQuant(q, deltas.UvAc, _bitDepth);
            // without errors to weigh a bit is worth 512: the costs are then the prices, exactly
            a[at + Vp9IArg.InterLambda] = InterLambdaDivisor == 0 ? 0 : lossless ? 512 : Math.Max(1, step * step / InterLambdaDivisor);
            a[at + Vp9IArg.IntraLambda] = !intra && InterLambdaDivisor > 0 ? a[at + Vp9IArg.InterLambda]   // a frame's blocks are compared by one measure
                : lossless ? 512 : Math.Max(1, step * step / IntraLambdaDivisor);
            bool stands = Vp9Segments.Has(segmentation, s, Vp9ParseKernels.SegLvlSkip), names = Vp9Segments.Has(segmentation, s, Vp9ParseKernels.SegLvlRefFrame);
            int reference = names ? segmentation.FeatureData[s, Vp9ParseKernels.SegLvlRefFrame] : stands ? Vp9Mi.LastFrame : -1;
            a[at + Vp9IArg.Still] = stands ? 1 : 0;
            a[at + Vp9IArg.Reference] = reference;
            still |= stands;
            givenIntra |= reference == Vp9Mi.IntraFrame;
            givenOlder |= reference > Vp9Mi.LastFrame;
        }
        if (givenOlder && !ChoosesReferences) throw new InvalidOperationException("Segments that predict from GOLDEN or ALTREF need GoldenReferences, MotionSearch and InterLambdaDivisor.");
        if (givenIntra && !(IntraBlocks && InterLambdaDivisor > 0 && DebugMvs == null)) throw new InvalidOperationException("Segments of intra blocks need IntraBlocks and InterLambdaDivisor.");
        // of the references that are one frame the first is searched
        for (int r = Vp9Mi.LastFrame; r <= Vp9Mi.AltrefFrame; r++) a[Vp9IArg.SameFrame + r] = Array.IndexOf(held, held[r - 1]) + 1;
        int mapPlace = _heldSegments.Map == 0 ? 1 : 0;
        a[Vp9IArg.SegmentMap] = segments != null ? SegmentMapAt(mapPlace) : 0;
        a[Vp9IArg.ZbinQ7] = lossless ? 0 : InterZbinQ7;
        a[Vp9IArg.RoundQ7] = lossless ? 0 : InterRoundQ7;
        a[Vp9IArg.IntraZbinQ7] = lossless ? 0 : IntraZbinQ7;
        a[Vp9IArg.IntraRoundQ7] = lossless ? 0 : IntraRoundQ7;
        a[Vp9IArg.Key] = intra ? 1 : 0;
        a[Vp9IArg.TxSelect] = txSelect ? 1 : 0;
        a[Vp9IArg.SmallBlocks] = SmallBlocks ? 1 : 0;
        a[Vp9IArg.Areas] = _areasAt;
        a[Vp9IArg.UnitCosts] = _unitCostsAt;
        bool tiny = !intra && MotionSearch && DebugMvs == null && InterLambdaDivisor > 0 && SmallBlocks && TinyBlocks;
        a[Vp9IArg.TinyBlocks] = tiny ? 1 : 0;
        a[Vp9IArg.TinyIntra] = SmallBlocks && TinyBlocks ? 1 : 0;
        a[Vp9IArg.RectangularIntra] = SmallBlocks && RectangularBlocks ? 1 : 0;
        int hw = (width + 1) >> 1, hh = (height + 1) >> 1, qw = (hw + 1) >> 1, qh = (hh + 1) >> 1;
        a[Vp9MArg.Width] = width;
        a[Vp9MArg.Height] = height;
        a[Vp9MArg.HalfW] = hw;
        a[Vp9MArg.HalfH] = hh;
        a[Vp9MArg.QuarterW] = qw;
        a[Vp9MArg.QuarterH] = qh;
        a[Vp9MArg.Stride] = layout.YStride;
        a[Vp9MArg.SrcAt] = 0;
        a[Vp9MArg.RefAt] = 0;   // the full-pel search gets the reference's own part of the pool
        // costs in SAD units of a 16x16 block, scaled with the quantizer step (a bit is worth about one step of error); the frame's, whatever the segments have: a search only
        int acStep = Vp9Dequantizer.AcQuant(baseQIndex, 0, _bitDepth);
        a[Vp9MArg.LengthCost] = 1 + acStep / 32;
        a[Vp9MArg.NewMvCost] = acStep * 3 / 2;
        bool search = !intra && MotionSearch && DebugMvs == null, filterSelect = search && SwitchableFilters && InterLambdaDivisor > 0;
        a[Vp9IArg.FilterSelect] = filterSelect ? 1 : 0;
        bool eighths = search && HighPrecisionVectors && InterLambdaDivisor > 0 && baseQIndex < HighPrecisionLimit;
        a[Vp9MArg.VectorFlags] = eighths ? _miCount * (Vp9Mi.Stride + 1) + 2 * _leafCount : 0;
        // The frame's probabilities: the saved context (or the defaults) for every choice's prices; the entropy pass changes them (WriteCompressedHeader)
        var info = FrameInfo(intra, filterSelect, lossless, options, eighths);
        // vp9_decode_frame: the previous frame's MVs are candidates when it was an inter frame of the same size, shown,
        // and this frame is not error resilient (a new size starts with a key frame)
        bool usesPrevious = !intra && !info.ErrorResilient && _lastFrameType == 1 && _lastShown && _lastSize == (width, height);
        // Two references for a block: one is the same for all such blocks (vp9_setup_compound_reference_mode), the one whose sign bias no other has. The pairs worth a try are
        // those of two different frames, each once
        var pairedWith = new List<int>();
        if (search && ChoosesReferences && CompoundPrediction && (info.SignBias[Vp9Mi.GoldenFrame] | info.SignBias[Vp9Mi.AltrefFrame]) != 0)
        {
            int always = info.SignBias[Vp9Mi.GoldenFrame] == 0 ? Vp9Mi.AltrefFrame : info.SignBias[Vp9Mi.AltrefFrame] == 0 ? Vp9Mi.GoldenFrame : Vp9Mi.LastFrame;
            a[Vp9IArg.CompoundPlace] = info.SignBias[always];
            int at = Vp9IArg.CompoundOther;
            for (int r = Vp9Mi.LastFrame; r <= Vp9Mi.AltrefFrame; r++)
            {
                if (r == always) continue;
                a[at++] = r;
                int frame = a[Vp9IArg.SameFrame + r];
                if (frame != a[Vp9IArg.SameFrame + always] && !pairedWith.Any(p => a[Vp9IArg.SameFrame + p] == frame)) pairedWith.Add(r);
            }
            if (pairedWith.Count > 0) a[Vp9IArg.Compound] = always;
        }
        _args.View.CopyFromCPU(a);   // frame metadata scalars
        if (segments != null) await PlaceSegmentsAsync(segments, a[Vp9IArg.SegmentMap]);   // before the first block is written

        int leaves = _leafCount;
        if (DebugMvs != null && !intra)
        {
            if (DebugMvs.Length != leaves) throw new ArgumentException($"DebugMvs must hold {leaves} MVs.");
            _mvs!.View.CopyFromCPU(DebugMvs);   // tests only
            _mvsSet = true;
        }
        else if (_mvsSet && !MotionSearch && !intra)
        {
            _mvs!.MemSetToZero();
            _mvsSet = false;
        }
        int residUnits = miCols * 2 * (miRows * 2) + 2 * ((miCols * 2) >> layout.SsX) * ((miRows * 2) >> layout.SsY);
        var pool = _frames.Pool;
        // the frames other than the one before that this one can predict from, as GOLDEN 2 and ALTREF 3
        var older = new List<int>();
        if (search && ChoosesReferences)
        {
            if (_refs.Golden != _refs.Last) older.Add(Vp9Mi.GoldenFrame);
            if (_refs.AltRef != _refs.Last && _refs.AltRef != _refs.Golden) older.Add(Vp9Mi.AltrefFrame);
        }
        var passes = new LaunchPacer(_acc);
        _contexts.BeginFrame(info);
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "frame context");
        ArrayView<int> frameContext = _contexts.Contexts.SubView((long)Vp9Ctx.Current * Vp9Ctx.Bytes, Vp9Ctx.Bytes);

        void SetupFrom(int phase, int reference, ArrayView<int> vectors) =>
            _setup(leaves, _args.View, _mi!.View, _sb!.View, vectors, _mvs8!.View, _refChoices!.View, _leafCosts!.View, phase, reference);
        bool byPosition = older.Count > 0 || givenOlder;   // also where a segment's reference is the frame before by another name
        int chosen = byPosition ? 0 : Vp9Mi.LastFrame;   // 0: each position's own reference
        void Setup(int phase) => SetupFrom(phase, chosen, _mvs!.View);
        // every position's vector into one reference, to `vectors`; the mode info has those blocks afterwards
        async Task SearchAsync(int reference, ArrayView<int> vectors)
        {
            // the reference's pyramid (the source's is there), every leaf's full-pel vector
            int refAt = a[Vp9RArg.Ref + (reference - 1) * 12], shift = layout.SampleShift;
            var plane = pool;
            if (from[reference - 1] is var other && (other.Width, other.Height) != (width, height))
            {
                // as large as this frame: vectors are counted in its pixels
                await LoadScalerAsync();
                _searchPlane ??= _acc.Allocate1D<byte>(layout.Bytes << shift);
                _scaler!.Plane(pool, refAt, other.YStride, other.Width, other.Height, _searchPlane.View, 0, layout.YStride, width, height, _bitDepth);
                (plane, refAt) = (_searchPlane.View, 0);
            }
            _downsample(hw * hh, plane, _half!.View, refAt, layout.YStride, width, height, hw * hh, hw);
            _downsample(qw * qh, _half.View, _quarter!.View, hw * hh, hw, hw, hh, qw * qh, qw);
            _fullPel(leaves, _quarter.View, _half.View, src, plane.SubView((long)refAt << shift, layout.Bytes << shift), _args.View, vectors);
            await passes.LaunchedAsync();
            SetupFrom(Vp9InterEncodeKernels.SetupWhole, reference, vectors);
            // half-pel, quarter-pel, then two passes of merging with the neighbours' MVs; the last pass leaves the
            // MVs in the mode info
            ArrayView<int> last = vectors, better = _mvsB!.View;
            for (int step = 0; step < 4; step++)   // an even number: the last one writes to `vectors`
            {
                _refine(leaves, pool, src, _leafPred!.View, _args.View, _mi!.View, last, better, _scratch!.View, Math.Min(step, 2), reference);
                (last, better) = (better, last);
                await passes.LaunchedAsync();
            }
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: motion search");
        }
        // the intra blocks, one launch per anti-diagonal of positions: all of them, or those that found (_intraFound) counts blocks on
        async Task IntraWavesAsync(int[]? found)
        {
            await LoadIntraAsync();   // loaded already, unless IntraModes or IntraBlocks changed since
            int leafCols = (miCols + 1) >> 1, leafRows = (miRows + 1) >> 1;
            var waves = new LaunchPacer(_acc);
            // whether an area of 8 << log2 pixels on their anti-diagonal d can have intra modes throughout: as many positions on each anti-diagonal of its 16x16 ones
            bool Covered(int log2, int d)
            {
                int side = 1 << (log2 - 1);
                for (int k = 0; k < 2 * side - 1; k++)
                {
                    int at = side * d + k;
                    if (found != null && (at > leafRows + leafCols - 2 || found[2 + at] < Math.Min(k + 1, 2 * side - 1 - k))) return false;
                }
                return true;
            }
            async Task PositionsAsync(int d, int rows)
            {
                if (d > leafRows + leafCols - 2 || found != null && found[2 + d] == 0) return;
                _intra!(Math.Min(leafRows, leafCols), pool, src, _args.View, _tables.View, frameContext, _mi!.View, _sb!.View, _levels!.View, _leafCosts!.View, _scratch!.View, d, rows);
                await waves.LaunchedAsync();
            }
            async Task AreasAsync(int log2, int d, int rows)
            {
                if (d > ((miRows - 1) >> log2) + ((miCols - 1) >> log2) || !Covered(log2, d)) return;
                _largeIntra!(DiagonalUnits(miCols, miRows, log2), pool, src, _args.View, _tables.View, frameContext, _mi!.View, _sb!.View, _levels!.View, _leafCosts!.View,
                    _scratch!.View, d, rows, log2);
                await waves.LaunchedAsync();
            }
            if (LargeIntraBlocks && Enumerable.Range(0, (leafRows + leafCols) >> 1).Any(d => Covered(2, d)))
            {
                await LoadLargeIntraAsync();   // loaded already, unless LargeIntraBlocks changed since
                // The areas of 64x64 by their anti-diagonals, of each the quarters in coding order, by theirs: the first (in even rows), the second and third (neither needs the
                // other), the last (in odd rows), then the area as one block. Each quarter of 32x32 in the same way from its 16x16 positions.
                int[] turns = { 1, 0, 2 };   // Vp9LargeIntraKernels.InTurn
                for (int d = 0; d <= ((miRows - 1) >> 3) + ((miCols - 1) >> 3); d++)
                {
                    for (int q = 0; q < 3; q++)
                    {
                        for (int p = 0; p < 3; p++) await PositionsAsync(2 * (2 * d + q) + p, turns[q] << 2 | turns[p]);
                        await AreasAsync(2, 2 * d + q, turns[q]);
                    }
                    await AreasAsync(3, d, 0);
                }
            }
            else
                for (int d = 0; d < leafRows + leafCols - 1; d++) await PositionsAsync(d, 0);
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "intra waves");
        }
        if (intra)
        {
            Setup(Vp9InterEncodeKernels.SetupWhole);
            await IntraWavesAsync(null);
        }
        else
        {
            if (search)
            {
                _downsample(hw * hh, src, _half!.View, 0, layout.YStride, width, height, 0, hw);
                _downsample(qw * qh, _half.View, _quarter!.View, 0, hw, hw, hh, 0, qw);
                await SearchAsync(Vp9Mi.LastFrame, _mvs!.View);
                _mvsSet = true;
            }
            else Setup(Vp9InterEncodeKernels.SetupWhole);
            // the prediction of the blocks as they are set up, then their transform sizes and levels (and what each position costs)
            async Task CodeAsync(int variant)
            {
                _predict(PredUnits(sbCols, sbRows), pool, _args.View, _mi!.View, _scratch!.View);
                await passes.LaunchedAsync();
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: predict");
                _forward(leaves, pool, src, _args.View, _tables.View, frameContext, _mi!.View, _sb!.View, _dq!.View, _levels!.View, _leafCosts!.View, variant);
                await passes.LaunchedAsync();
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: forward transform + quantize");
            }
            bool costsKnown = older.Count > 0;   // what each position costs as one block with the regular filter
            if (byPosition)
            {
                await LoadReferenceChoiceAsync();   // loaded already, unless GoldenReferences changed since
                bool pairs = pairedWith.Count > 0;
                void KeepVectors(int reference, ArrayView<int> vectors)
                {
                    if (pairs) _vectorsByReference!.View.AsContiguous().SubView((reference - 1L) * leaves, leaves).CopyFrom(vectors);
                }
                KeepVectors(Vp9Mi.LastFrame, _mvs!.View);   // before a better reference's take their places
                void Choose(int tried) => _referenceChoice!(leaves, _args.View, _mi!.View, _leafCosts!.View, _mvs!.View, _mvsTried!.View, _refChoices!.View, tried);
                if (still) SetupFrom(Vp9InterEncodeKernels.SetupWhole, Vp9Mi.LastFrame, _mvs!.View);   // the search left vectors in the records of still blocks too
                if (older.Count > 0) await CodeAsync(0);
                Choose(Vp9Mi.LastFrame);
                foreach (int reference in older)
                {
                    await SearchAsync(reference, _mvsTried!.View);
                    KeepVectors(reference, _mvsTried.View);
                    if (still) SetupFrom(Vp9InterEncodeKernels.SetupWhole, reference, _mvsTried.View);
                    await CodeAsync(Vp9InterEncodeKernels.OtherReference);
                    Choose(reference);
                }
                if (pairs)
                {
                    await LoadCompoundAsync();   // loaded with the first frame that has pairs
                    _compoundFound!.MemSetToZero();
                    ArrayView<int> alone = _vectorsByReference!.View;
                    void Pair(int other, int choose, ArrayView<int> vectors) => _compoundChoice!(leaves, _args.View, _mi!.View, _sb!.View, _leafCosts!.View, _mvs!.View, vectors, _refChoices!.View,
                        _compoundFound.View, other, choose);
                    foreach (int other in pairedWith)
                    {
                        Pair(other, 0, alone);
                        var vectors = alone;
                        if (JointVectors)
                        {
                            await LoadPairRefineAsync();
                            _pairVectors ??= _acc.Allocate1D<int>(9L * leaves);
                            _pairVectors.View.SubView(0, 3L * leaves).CopyFrom(alone);
                            _pairVectors.View.SubView(6L * leaves, 3L * leaves).CopyFrom(alone);
                            int set = 0;
                            for (int step = 0; step < Vp9MotionSearchKernels.PairMerge + 2; step++)
                            {
                                _pairRefine!(leaves, pool, src, _leafPred!.View, _args.View, _mi!.View, _pairVectors.View, _scratch!.View, Math.Min(step, Vp9MotionSearchKernels.PairMerge), set);
                                set = 1 - set;
                                await passes.LaunchedAsync();
                            }
                            vectors = _pairVectors.View.SubView(set * 3L * leaves, 3L * leaves);
                            Pair(other, 0, vectors);
                        }
                        await CodeAsync(Vp9InterEncodeKernels.OtherReference);
                        Pair(other, 1, vectors);
                    }
                    LastCompoundPositions = (await _compoundFound.CopyToHostAsync())[0];   // one int: whether the header lets blocks have two, which costs each block a bool
                    await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: two references");
                }
                Setup(Vp9InterEncodeKernels.SetupWhole);
            }
            else if (still) Setup(Vp9InterEncodeKernels.SetupWhole);   // as above
            if (eighths)
            {
                await LoadVectorFlagsAsync();   // loaded already, unless HighPrecisionVectors changed since
                await LoadReferenceChoiceAsync();
                if (!costsKnown)
                {
                    await CodeAsync(0);
                    costsKnown = true;
                }
                for (int phase = 0; phase < 2; phase++)
                    _vectorFlags!(sbCols * sbRows, _args.View, _mi!.View, _maps!.View, usesPrevious ? _mapCur * _mapInts : -1, phase);   // that frame's map: they change places below
                // every position's neighbours in eighths, two passes of merging, then what costs less
                void Refine(ArrayView<int> vectors, ArrayView<int> better, int mode) =>
                    _refine(leaves, pool, src, _leafPred!.View, _args.View, _mi!.View, vectors, better, _scratch!.View, mode, 0);
                Refine(_mvs!.View, _mvsB!.View, 3);
                Refine(_mvsB.View, _mvsTried!.View, 2);
                Refine(_mvsTried.View, _mvsB.View, 2);
                await passes.LaunchedAsync();
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: vectors in eighths");
                SetupFrom(Vp9InterEncodeKernels.SetupWhole, chosen, _mvsB.View);
                await CodeAsync(1);
                _referenceChoice!(leaves, _args.View, _mi!.View, _leafCosts!.View, _mvs.View, _mvsB.View, _refChoices!.View, 0);
                Setup(Vp9InterEncodeKernels.SetupWhole);
            }
            bool small = search && SmallBlocks && InterLambdaDivisor > 0;
            if (small)
            {
                // every position as one block and, where an 8x8 unit found a better vector than the position's, as four; then as two halves, in both ways; what costs least stays
                await LoadSmallAsync();   // loaded already, unless SmallBlocks changed since
                int parts = RectangularBlocks ? Vp9InterEncodeKernels.Columns : Vp9InterEncodeKernels.Quarters;
                for (int part = Vp9InterEncodeKernels.Quarters; part <= parts; part++)
                {
                    _smallRefine!(miCols * miRows, pool, src, _leafPred!.View, _args.View, _mi!.View, _mvs!.View, _refChoices!.View, _mvs8!.View, _scratch!.View, chosen, part);
                    await passes.LaunchedAsync();
                }
                if (tiny)
                {
                    await LoadTinyAsync();   // loaded already, unless TinyBlocks changed since
                    _tinyRefine!(miCols * miRows, pool, src, _leafPred!.View, _args.View, _mi!.View, _refChoices!.View, _mvs8!.View, _scratch!.View, chosen);
                    await passes.LaunchedAsync();
                }
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: vectors of 8x8 units, halves and parts");
                if (!costsKnown)
                {
                    Setup(Vp9InterEncodeKernels.SetupWhole);   // that search used the records
                    await CodeAsync(0);
                    costsKnown = true;
                }
                for (int part = Vp9InterEncodeKernels.Quarters; part <= parts; part++)
                {
                    Setup(Vp9InterEncodeKernels.SetupTry(part - 1, part));   // writes every position's records
                    bool divided = tiny && part == Vp9InterEncodeKernels.Quarters;
                    await CodeAsync(divided ? Vp9InterEncodeKernels.Units : 1);
                    if (divided)
                    {
                        Setup(Vp9InterEncodeKernels.SetupTiny);
                        await CodeAsync(Vp9InterEncodeKernels.TinyUnits);
                    }
                }
                Setup(Vp9InterEncodeKernels.SetupTry(parts, Vp9InterEncodeKernels.Whole));
            }
            if (filterSelect)
            {
                await LoadFilterChoiceAsync();   // loaded already, unless SwitchableFilters changed since
                void Filters(int tried, int next) => _filterChoice!(leaves, _args.View, _mi!.View, _leafCosts!.View, _filters!.View, tried, next);
                if (!costsKnown) await CodeAsync(0);
                for (int filter = (int)Vp9Interp.EightTapSmooth; filter <= (int)Vp9Interp.EightTapSharp; filter++)
                {
                    Filters(filter - 1, filter);
                    await CodeAsync(1);
                }
                Filters((int)Vp9Interp.EightTapSharp, 0);
            }
            bool large = LargeBlocks && InterLambdaDivisor > 0;
            bool intraBlocks = IntraBlocks && InterLambdaDivisor > 0 && DebugMvs == null;
            if ((large || intraBlocks) && !costsKnown && !filterSelect) await CodeAsync(0);
            int[]? found = null;
            if (intraBlocks)
            {
                await LoadIntraTestAsync();   // loaded already, unless IntraBlocks changed since
                _intraFound!.View.MemSetToZero();
                _intraTest!(leaves, src, _args.View, _tables.View, frameContext, _mi!.View, _leafCosts!.View, _intraFound.View);
                found = await _intraFound.CopyToHostAsync();   // a few ints: which launches the frame needs
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: intra block test");
                LastIntraPositions = found[0];
                if (100L * (found[0] - found[1]) > (long)MaxIntraPercent * leaves) return 0;
            }
            if (large)
            {
                await LoadLargeAsync();   // loaded already, unless LargeBlocks changed since
                void Area(int log2, int shape, int phase) => _area!(Vp9LargeBlockKernels.Areas(miCols, miRows, log2), _args.View, _mi!.View, _sb!.View, _mvs!.View, _refChoices!.View,
                    _filters!.View, _scratch!.View, log2, shape, phase, chosen);
                for (int log2 = 2; log2 <= 3; log2++)
                    for (int shape = Vp9LargeBlockKernels.One; shape <= (RectangularBlocks ? Vp9LargeBlockKernels.Columns : Vp9LargeBlockKernels.One); shape++)
                    {
                        Area(log2, shape, Vp9LargeBlockKernels.Gather);
                        _areaSad!(4 * leaves, pool, src, _leafPred!.View, _args.View, _mi!.View, _scratch!.View, log2, shape);
                        await passes.LaunchedAsync();
                        Area(log2, shape, Vp9LargeBlockKernels.Pick);
                        _predict(PredUnits(sbCols, sbRows), pool, _args.View, _mi.View, _scratch.View);
                        LargePass(log2, shape);
                        await passes.LaunchedAsync();
                    }
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: large blocks");
                // the positions' own blocks as they were chosen, and over them the areas that cost less
                Setup(small ? Vp9InterEncodeKernels.SetupKept : Vp9InterEncodeKernels.SetupWhole);
                if (filterSelect) _filterChoice!(leaves, _args.View, _mi.View, _leafCosts!.View, _filters!.View, -1, 0);
                if (LastIntraPositions > 0) Setup(Vp9InterEncodeKernels.SetupIntra);
                for (int log2 = 2; log2 <= 3; log2++) Area(log2, 0, Vp9LargeBlockKernels.Final);
            }
            else if (LastIntraPositions > 0) Setup(Vp9InterEncodeKernels.SetupIntra);
            await CodeAsync(-1);
            if (large)
                for (int log2 = 2; log2 <= 3; log2++) LargePass(log2, Vp9LargeBlockKernels.Split);
            void LargePass(int log2, int shape) => _large!(Vp9LargeBlockKernels.Areas(miCols, miRows, log2), pool, src, _args.View, _tables.View, frameContext, _mi!.View, _sb!.View,
                _dq!.View, _levels!.View, _leafCosts!.View, _scratch!.View, log2, shape);
            _residual(residUnits, pool, _args.View, _tables.View, _mi!.View, _sb!.View, _dq!.View, _scratch!.View);
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: residual reconstruction");
            if (LastIntraPositions > 0) await IntraWavesAsync(found);   // they predict from the inter blocks around them
        }

        // the blocks' sizes are known: how their segments are coded
        if (segments != null)
        {
            if (segments.Map == null) _settleSegments(_leafCount, _args.View, _mi!.View, a[Vp9IArg.SegmentMap]);
            segmentation = await CodeSegmentsAsync(segmentation, forgotten);
        }
        // the entropy pass's per-frame arguments: counting, the MV maps (this frame's and the previous frame's)
        var e = _entropyArgsHost;
        Vp9PArg.SetSegments(e, segmentation);
        if (!intra) _mapCur ^= 1;
        e[Vp9PArg.IntraOnly] = intra ? 1 : 0;
        e[Vp9PArg.Interp] = (int)info.InterpFilter;
        e[Vp9PArg.CountsOn] = !info.FrameParallel || ForwardUpdates ? 1 : 0;
        e[Vp9PArg.AllowHp] = eighths ? 1 : 0;
        e[Vp9PArg.UsePrevMvs] = usesPrevious ? 1 : 0;
        for (int r = 0; r < 4; r++) e[Vp9PArg.SignBias + r] = info.SignBias[r];
        e[Vp9PArg.CurMvOffset] = _mapCur * _mapInts;
        e[Vp9PArg.PrevMvOffset] = (1 - _mapCur) * _mapInts;
        e[Vp9EArg.TileLog2Cols] = grid.Log2Cols;
        e[Vp9EArg.TxModeSelect] = txSelect ? 1 : 0;
        e[Vp9EArg.Compound] = LastCompoundPositions > 0 ? 1 : 0;
        e[Vp9EArg.CompoundAlways] = a[Vp9IArg.Compound];
        e[Vp9EArg.CompoundOther] = a[Vp9IArg.CompoundOther];
        e[Vp9EArg.CompoundOther + 1] = a[Vp9IArg.CompoundOther + 1];
        e[Vp9PArg.Lossless] = lossless ? 1 : 0;
        _entropyArgs.View.CopyFromCPU(e);   // frame metadata scalars
        await LoadEntropyAsync();   // loaded already, unless SerialEntropy or WalkerEntropy changed since
        var pacer = new LaunchPacer(_acc);
        // The compressed header, with the changes that save bits by the symbols counted so far, and the frame's context as it leaves it, read by the decoder's
        // own reader (which also keeps the tx mode the adaptation needs)
        void WriteCompressedHeader()
        {
            if (ForwardUpdates) _chooseProbs(Vp9Ctx.Bytes, _state.View, _contexts.Contexts, _tables.View, _probNodes.View, _probChoices.View);
            else _probChoices.View.MemSetToZero();
            _compressed(1, _compressedHeader.View, _compressedLen.View, _headerSegments.View, _probChoices.View, _tables.View, intra ? 1 : 0, lossless ? 0 : txSelect ? 4 : 3,
                (filterSelect ? 1 : 0) | ((info.SignBias[2] | info.SignBias[3]) << 1) | (LastCompoundPositions > 0 ? 4 : 0) | (eighths ? 8 : 0));
            _contexts.ReadCompressedHeader(_compressedHeader.View, 0, info);
        }
        if (WalkerEntropy && !intra)
        {
            WriteCompressedHeader();   // changes nothing
            for (int tile = 0; tile < grid.Count; tile++)
            {
                var (c0, c1, r0, r1) = grid.Tile(tile);
                if (tile > 0)
                {
                    // a fresh walk and bool coder per tile (and left contexts); the above contexts and the counts carry on
                    _state.View.SubView(0, Vp9InterEntropy.Above).MemSetToZero();
                    _state.View.SubView(Vp9InterEntropy.Left, Vp9InterEntropy.Counts - Vp9InterEntropy.Left).MemSetToZero();
                }
                int tileSlots = (c1 - c0) * (r1 - r0) * 16;
                int steps = (tileSlots + Vp9InterEntropy.LeavesPerLaunch - 1) / Vp9InterEntropy.LeavesPerLaunch;
                var tileOut = _tile.View.SubView((long)tile * tileStride, tileStride);
                for (int s = 0; s < steps; s++)
                {
                    _entropy(1, tileOut, _tileLen.View.SubView(tile, 1), _levels.View, _mi.View, _entropyArgs.View, frameContext, _tables.View,
                        _key.ByteConsts, _key.UshortConsts, _state.View, _maps!.View, Vp9InterEntropy.LeavesPerLaunch,
                        c0 | (r0 << 16), (c1 - c0) | ((r1 - r0) << 16));
                    await pacer.LaunchedAsync();
                    await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: entropy step");
                }
            }
        }
        else
        {
            // the inter modes, one anti-diagonal of superblocks per launch (a block's mode context reads the modes of the
            // blocks above and left of it), then every tile's symbols
            for (int d = 0; d < sbRows + sbCols - 1 && !intra; d++)
            {
                _modes(Math.Min(sbRows, sbCols), _mi.View, _entropyArgs.View, frameContext, _tables.View, _maps!.View, _nearest!.View, d);
                await pacer.LaunchedAsync();
            }
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "inter: modes (diagonals)");
            await EncodeTilesAsync(grid, tileStride, frameContext, pacer, WriteCompressedHeader);
        }
        // libvpx's backward adaptation from the frame's counts (not in frame parallel mode), then the save: what the next frame with this context starts from (neither when
        // frames are error resilient or keep their probabilities to themselves; a key frame's header then has refresh_frame_context = 0)
        if (info.RefreshFrameContext) _contexts.Adapt(info, _state.View.SubView(Vp9InterEntropy.Counts, Vp9Cnt.Size), 1);
        _contexts.EndFrame(info);
        (_lastFrameType, _lastShown, _lastSize) = (info.FrameType, info.ShowFrame, (width, height));
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "adaptation + save");
        // After the blocks' modes are known: the filter's deltas ask whether a block is coded as one with the zero vector, and such a vector can also be NEARESTMV's.
        // Of the filter the frame's bytes have only what the header says
        if (LoopFilter && !lossless) await FilterAsync(cur, layout, baseQIndex, key: info.FrameType == 0, segmentation);
        var header = info with
        {
            Profile = ProfileOf(_chroma, _bitDepth), BitDepth = _bitDepth, ColorSpace = (int)ColorSpace, ColorRange = FullRange ? 1 : 0, SubsamplingX = layout.SsX, SubsamplingY = layout.SsY,
            Width = width, Height = height, RenderWidth = RenderSize?.Width ?? width, RenderHeight = RenderSize?.Height ?? height, RefSizes = System.Array.ConvertAll(from, l => (l.Width, l.Height)),
            RefreshFrameFlags = stored, LoopFilter = FilterInfo(LastFilterLevel), Segmentation = segmentation,
            BaseQIndex = baseQIndex, YDcDeltaQ = deltas.YDc, UvDcDeltaQ = deltas.UvDc, UvAcDeltaQ = deltas.UvAc,
            Log2TileCols = grid.Log2Cols, Log2TileRows = grid.Log2Rows,
        };
        var (headerBytes, lengthAt) = Vp9HeaderWriter.Write(header, new[] { _refs.LastSlot, _refs.GoldenSlot, _refs.AltRefSlot }, ref _heldDeltas);
        LastSegmentation = segmentation;
        // A frame without segments: the next one that has them sends all of them again
        _heldSegments = segments != null ? (segmentation, mapPlace) : (null, -1);
        DeviceTransfer.Upload(_uncompressedHeader.View, headerBytes);
        _placeLength(1, _uncompressedHeader.View, _compressedLen.View, _uncompressedLen.View, lengthAt, headerBytes.Length);
        _assemble.RunTiles(_uncompressedHeader.View, _compressedHeader.View, _tile.View, tileStride, _tileLen.View, grid.Count,
            output, _frameLen.View, _uncompressedLen.View, _compressedLen.View);
        await _acc.SynchronizeAsync();
        long length = (await _frameLen.CopyToHostAsync())[0];
        if (length < 0) throw new InvalidOperationException("VP9 encode: the tile outgrew its buffer; the frame was not assembled.");
        return (int)length;
    }

    /// <summary>
    /// The frame's tiles from its mode info, block table, eobs and levels (<see cref="Vp9BlockSymbols.SymbolsKernel"/>): every tile's symbols counted (with the
    /// frame's symbol counts), then <paramref name="counted"/>, which may change <paramref name="frameContext"/>, then per tile the symbols written window by window
    /// and coded by the tile's own coder into its slot of <c>_tile</c>.
    /// </summary>
    private async Task EncodeTilesAsync(Vp9TileGrid grid, int tileStride, ArrayView<int> frameContext, LaunchPacer pacer, Action counted)
    {
        bool serial = SerialEntropy;
        var coder = serial ? _serialCoder! : _boolCoder!;
        // the coder's buffers for the largest tile, before any tile is queued (growing one later frees a buffer
        // queued work of an earlier tile still uses)
        int maxSlots = 0;
        for (int tile = 0; tile < grid.Count; tile++)
        {
            var (c0, c1, r0, r1) = grid.Tile(tile);
            maxSlots = Math.Max(maxSlots, (c1 - c0) * (r1 - r0) * Vp9BlockSymbols.SlotsPerSuperblock);
        }
        coder.Prepare(maxSlots, tileStride);
        // a tile's part of _slotCounts: whole superblocks, 256 bytes each (WebGPU binds a part of a buffer from such a boundary on)
        ArrayView<int> TileSlots(int tile, out int slots, out Vp9BlockSymbolParams tileParams)
        {
            int first = 0;
            for (int before = 0; before < tile; before++)
            {
                var (b0, b1, a0, a1) = grid.Tile(before);
                first += (b1 - b0) * (a1 - a0) * Vp9BlockSymbols.SlotsPerSuperblock;
            }
            var (c0, c1, r0, r1) = grid.Tile(tile);
            slots = (c1 - c0) * (r1 - r0) * Vp9BlockSymbols.SlotsPerSuperblock;
            tileParams = new Vp9BlockSymbolParams { SbColStart = c0, SbRowStart = r0, TileSbCols = c1 - c0 };
            return _slotCounts!.View.SubView(first, slots);
        }
        void Symbols(ArrayView<int> slotCounts, int slots, Vp9BlockSymbolParams p) => _symbols!(slots, _levels!.View, _mi!.View, _sb!.View, _entropyArgs.View, frameContext,
            _tables.View, _state.View, _nearest!.View, slotCounts, coder.Offsets, coder.Window, p);
        for (int tile = 0; tile < grid.Count; tile++)
        {
            var slotCounts = TileSlots(tile, out int slots, out var sp);
            Symbols(slotCounts, slots, sp);   // offsets and window are not used here
            await pacer.LaunchedAsync();
        }
        counted();
        await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "symbols: count, probabilities + compressed header");
        for (int tile = 0; tile < grid.Count; tile++)
        {
            var slotCounts = TileSlots(tile, out int slots, out var sp);
            int superblocks = slots / Vp9BlockSymbols.SlotsPerSuperblock;
            var tileOut = _tile!.View.SubView((long)tile * tileStride, tileStride);
            var lengthOut = _tileLen.View.SubView(tile, 1);
            coder.Prepare(slots, tileStride);
            coder.Begin(slotCounts, slots, tileStride);
            // the parallel coder: enough windows for the most symbols the tile can have, those past its end exit at once
            int total = serial ? await coder.SymbolCountAsync() : 0;
            int waves = serial ? (total + coder.WindowSymbols - 1) / coder.WindowSymbols
                : coder.WaveCount((long)superblocks * Vp9BlockSymbols.MaxSymbolsPerSuperblock(_dqStride, _bitDepth) + 1);   // a coefficient for each sample
            for (int w = 0; w < waves; w++)
            {
                Symbols(slotCounts, slots, sp with { Write = 1, WindowBase = checked(w * coder.WindowSymbols), WindowSymbols = coder.WindowSymbols });
                if (serial) await coder.CodeWaveSeriallyAsync(w, total, tileOut, lengthOut, vp9: true, pacer);
                else
                {
                    coder.CodeWave(w);
                    await pacer.LaunchedAsync();
                }
                await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "symbols + bool coder, wave");
            }
            if (!serial) coder.Finish(tileOut, lengthOut, vp9: true);
            await Vp9KeyframeEncoderGpu.TraceLaunchAsync(_acc, "carries + bytes");
        }
    }

    /// <summary>
    /// What the decoder's frame context class needs to know of a frame this encoder writes (the fields its
    /// BeginFrame / ReadCompressedHeader / Adapt / EndFrame read; the header kernels write the same choices).
    /// </summary>
    private Vp9FrameInfo FrameInfo(bool intra, bool filterSelect = false, bool lossless = false, Vp9FrameOptions? options = null, bool eighths = false)
    {
        bool intraOnly = options is { IntraOnly: true }, key = intra && !intraOnly, resilient = ErrorResilient && !key;
        // such frames start from the defaults or from context 0 (vp9_setup_past_independence), and decoders forget the sign biases
        bool resets = intra || resilient;
        int context = options?.Context ?? 0;
        var reset = key || resilient ? Vp9ContextReset.All : intraOnly ? options!.ResetContexts : Vp9ContextReset.None;
        return new()
        {
            FrameType = key ? 0 : 1,
            LastFrameType = _lastFrameType == 0 ? 0 : 1,
            ShowFrame = options?.Show ?? true,
            IntraOnly = intraOnly,
            SignBias = new[] { 0, 0, !resets && options is { GoldenSignBias: true } ? 1 : 0, !resets && options is { AltRefSignBias: true } ? 1 : 0 },   // intra, LAST, GOLDEN, ALTREF
            ErrorResilient = resilient,
            FrameParallel = FrameParallel || resilient,
            RefreshFrameContext = !ErrorResilient && options is not { KeepProbabilities: false },
            FrameContextIdx = resets ? 0 : context,
            ContextReset = reset,
            ContextResetIdx = resets ? context : 0,
            ResetFrameContext = key || resilient ? 0 : reset switch { Vp9ContextReset.One => 2, Vp9ContextReset.All => 3, _ => 0 },
            InterpFilter = filterSelect ? Vp9Interp.Switchable : Vp9Interp.EightTap,
            AllowHighPrecisionMv = eighths,
            Lossless = lossless,
            UncompressedHeaderBytes = 0,
            FirstPartitionSize = (int)_compressedHeader.Length,   // the reader's bound: the whole (zeroed) buffer
            LoopFilter = DefaultFilter.Info(0),   // the filter runs last: the header has what it did
            Segmentation = Vp9EncoderLoopFilterGpu.NoSegments,
            Dequant = new short[8, 4],
        };
    }

    /// <summary>
    /// Encode the next frame from managed, tightly packed planes (4:2:0 and a byte a sample, or as <see cref="Chroma"/> and <see cref="BitDepth"/> say); returns the frame's bytes (a terminal CPU
    /// sink: desktop and small inputs).
    /// </summary>
    public async Task<(byte[] Bytes, bool IsKeyFrame)> EncodeFrameAsync(
        ReadOnlyMemory<byte> yPlane, ReadOnlyMemory<byte> uPlane, ReadOnlyMemory<byte> vPlane,
        int width, int height, int baseQIndex = 30, bool forceKeyFrame = false)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        int uvWidth = (width + SsX) >> SsX, uvHeight = (height + SsY) >> SsY;
        int row = width << SampleShift, uvRow = uvWidth << SampleShift;
        DeviceTransfer.UploadPlane(_stageY, yPlane, row, row, height, nameof(yPlane));
        DeviceTransfer.UploadPlane(_stageU, uPlane, uvRow, uvRow, uvHeight, nameof(uPlane));
        DeviceTransfer.UploadPlane(_stageV, vPlane, uvRow, uvRow, uvHeight, nameof(vPlane));
        _stageOut.Ensure(GetMaxEncodedSize(width, height, _chroma, _bitDepth));
        var frame = await EncodeFrameAsync(_stageY.View, _stageU.View, _stageV.View, width, height, _stageOut.View, baseQIndex, forceKeyFrame);
        return (await DeviceTransfer.DownloadAsync(_stageOut.View, frame.Length), frame.IsKeyFrame);
    }

    /// <summary>
    /// Tests / diagnostics: the last encoded frame's reconstruction, the cropped planes (Y, U, V, tight): what a decoder
    /// shows for that frame (for a hidden one: would show).
    /// </summary>
    internal async Task<byte[]> ReadReconAsync()
    {
        if (_refs.Last < 0) throw new InvalidOperationException("No frame has been encoded.");
        var l = _frames.Layout(_current);
        long b = _frames.Offset(_current);
        int uvW = l.UvCropWidth, uvH = l.UvCropHeight;
        long total = (long)l.Width * l.Height + 2L * uvW * uvH << l.SampleShift;
        using var dst = _acc.Allocate1D<byte>(total);
        var pack = _pack ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, long, long, long, int>(
            Vp9OutputKernels.PackPlanesKernel);
        pack((int)total, _frames.Pool, dst.View, l.Width, l.Height, uvW, uvH, l.YStride, l.UvStride, b, b + l.UOffset, b + l.VOffset, l.SampleShift);
        return await dst.View.CopyToHostAsync();
    }

    /// <summary>
    /// Tests / diagnostics: the MV of every 16x16 position of the last inter frame (the layout of
    /// <see cref="DebugMvs"/>): what the motion search chose. A few ints per frame, tests only.
    /// </summary>
    internal async Task<int[]> ReadMvsAsync()
    {
        if (_mvs == null) throw new InvalidOperationException("No frame has been encoded.");
        return await _mvs.View.CopyToHostAsync();
    }

    /// <summary>Tests: how many blocks of the last frame have each intra luma mode (0 .. 9) and chroma mode (10 .. 19).</summary>
    internal async Task<int[]> ReadIntraModesAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[20];
        for (int rec = 0; rec < _miCount; rec++)
        {
            int b = rec * Vp9Mi.Stride;
            if (mi[_miCount * Vp9Mi.Stride + rec] != rec || mi[b + Vp9Mi.Ref0] != Vp9Mi.IntraFrame) continue;
            used[mi[b + Vp9Mi.Mode]]++;
            used[10 + mi[b + Vp9Mi.UvMode]]++;
        }
        return used;
    }

    /// <summary>Tests: how many blocks of the last frame have each size (BLOCK_4X4 0 .. BLOCK_64X64 12).</summary>
    internal async Task<int[]> ReadBlockSizesAsync(bool onlyIntra = false)
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[13];
        for (int rec = 0; rec < _miCount; rec++)
            if (mi[_miCount * Vp9Mi.Stride + rec] == rec && (!onlyIntra || mi[rec * Vp9Mi.Stride + Vp9Mi.Ref0] == Vp9Mi.IntraFrame)) used[mi[rec * Vp9Mi.Stride + Vp9Mi.SbType]]++;
        return used;
    }

    /// <summary>Tests: how many blocks of the last frame are intra (0) or predict from LAST, GOLDEN and ALTREF (1 .. 3).</summary>
    internal async Task<int[]> ReadReferencesAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[4];
        for (int rec = 0; rec < _miCount; rec++)
            if (mi[_miCount * Vp9Mi.Stride + rec] == rec) used[mi[rec * Vp9Mi.Stride + Vp9Mi.Ref0]]++;
        return used;
    }

    /// <summary>Tests: how many blocks of the last frame have a vector with eighths of a pixel, and how many of those code it (NEWMV).</summary>
    internal async Task<(int Blocks, int New)> ReadEighthsAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        int blocks = 0, coded = 0;
        for (int rec = 0; rec < _miCount; rec++)
        {
            int b = rec * Vp9Mi.Stride;
            if (mi[_miCount * Vp9Mi.Stride + rec] != rec || mi[b + Vp9Mi.Ref0] <= Vp9Mi.IntraFrame || (mi[b + Vp9Mi.Mv0] & 0x10001) == 0) continue;
            blocks++;
            if (mi[b + Vp9Mi.Mode] == Vp9ParseKernels.NewMv) coded++;
        }
        return (blocks, coded);
    }

    /// <summary>
    /// Tests: how many blocks of the last frame have two references, how many of those are larger than 16x16, and how many have a vector into each that is not zero and none a
    /// decoder predicts (NEWMV).
    /// </summary>
    internal async Task<(int Blocks, int Large, int NewVectors)> ReadCompoundAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        int blocks = 0, large = 0, vectors = 0;
        for (int rec = 0; rec < _miCount; rec++)
        {
            int b = rec * Vp9Mi.Stride;
            if (mi[_miCount * Vp9Mi.Stride + rec] != rec || mi[b + Vp9Mi.Ref0] <= Vp9Mi.IntraFrame || mi[b + Vp9Mi.Ref1] <= Vp9Mi.IntraFrame) continue;
            blocks++;
            if (mi[b + Vp9Mi.SbType] > 6) large++;
            if (mi[b + Vp9Mi.Mode] == Vp9ParseKernels.NewMv && mi[b + Vp9Mi.Mv0] != 0 && mi[b + Vp9Mi.Mv1] != 0) vectors++;
        }
        return (blocks, large, vectors);
    }

    /// <summary>
    /// Tests: how many 8x8 units of each segment (8 rows) the last frame has in intra blocks (0) and in blocks that predict from LAST, GOLDEN and ALTREF (1 .. 3), how many in
    /// blocks with coefficients (4) and with a vector other than zero (5); and whether every unit's block has the segment of its position in the map.
    /// </summary>
    internal async Task<(int[,] Units, bool AsMapped)> ReadSegmentsAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[Vp9Segments.Count, 6];
        bool asMapped = true;
        int miCols = (_width + 7) >> 3;
        for (int unit = 0; unit < _miCount; unit++)
        {
            int b = mi[_miCount * Vp9Mi.Stride + unit] * Vp9Mi.Stride, s = mi[b + Vp9Mi.SegmentId], reference = mi[b + Vp9Mi.Ref0];
            used[s, reference]++;
            if (mi[b + Vp9Mi.Skip] == 0) used[s, 4]++;
            if (reference > Vp9Mi.IntraFrame && mi[b + Vp9Mi.Mv0] != 0) used[s, 5]++;
            if (_heldSegments.Map >= 0) asMapped &= mi[SegmentMapAt(_heldSegments.Map) + unit / miCols / 2 * ((miCols + 1) / 2) + unit % miCols / 2] % 8 == s;
        }
        return (used, asMapped);
    }

    /// <summary>Tests: how many inter blocks of the last frame have the zero vector, coded as ZEROMV and as another mode.</summary>
    internal async Task<(int AsZero, int AsOther)> ReadZeroVectorsAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        int asZero = 0, asOther = 0;
        for (int rec = 0; rec < _miCount; rec++)
        {
            int b = rec * Vp9Mi.Stride;
            if (mi[_miCount * Vp9Mi.Stride + rec] != rec || mi[b + Vp9Mi.Ref0] <= Vp9Mi.IntraFrame || mi[b + Vp9Mi.Mv0] != 0) continue;
            if (mi[b + Vp9Mi.Mode] == Vp9ParseKernels.ZeroMv) asZero++;
            else asOther++;
        }
        return (asZero, asOther);
    }

    /// <summary>Tests: how many inter blocks of the last frame have each interpolation filter (<see cref="Vp9Interp"/> 0 .. 2).</summary>
    internal async Task<int[]> ReadFiltersAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[3];
        for (int rec = 0; rec < _miCount; rec++)
            if (mi[_miCount * Vp9Mi.Stride + rec] == rec && mi[rec * Vp9Mi.Stride + Vp9Mi.Ref0] > Vp9Mi.IntraFrame) used[mi[rec * Vp9Mi.Stride + Vp9Mi.Interp]]++;
        return used;
    }

    /// <summary>Tests: how many blocks of the last frame have each transform size (0 .. 3: 4x4 .. 32x32), intra blocks and at 4 .. 7 inter blocks that are not skipped.</summary>
    internal async Task<int[]> ReadTransformSizesAsync()
    {
        var mi = await _mi!.View.CopyToHostAsync();
        var used = new int[8];
        for (int rec = 0; rec < _miCount; rec++)
        {
            int b = rec * Vp9Mi.Stride;
            if (mi[_miCount * Vp9Mi.Stride + rec] != rec) continue;
            bool intra = mi[b + Vp9Mi.Ref0] == Vp9Mi.IntraFrame;
            if (intra || mi[b + Vp9Mi.Skip] == 0) used[(intra ? 0 : 4) + mi[b + Vp9Mi.TxSize]]++;
        }
        return used;
    }

    /// <summary>Tests: the last inter frame's symbol counts (the decoder's FRAME_COUNTS layout, <see cref="Vp9Cnt"/>).</summary>
    internal async Task<int[]> ReadCountsAsync() => await _state.View.SubView(Vp9InterEntropy.Counts, Vp9Cnt.Size).CopyToHostAsync();

    /// <summary>Tests: the frame contexts (four saved + the current one, <see cref="Vp9Ctx"/>).</summary>
    internal Task<int[]> ReadContextsAsync() => _contexts.ReadContextsAsync();

    /// <summary>Release every resource the encoder owns.</summary>
    public void Dispose()
    {
        _key.Dispose();
        _pad.Dispose();
        _assemble.Dispose();
        _frames.Dispose();
        _scaler?.Dispose(); _shrunk?.Dispose(); _searchPlane?.Dispose(); _pairVectors?.Dispose();
        _tables.Dispose(); _contexts.Dispose(); _args.Dispose(); _entropyArgs.Dispose(); _state.Dispose(); _segmentCounts.Dispose(); _maps?.Dispose();
        _compressedHeader.Dispose(); _headerSegments.Dispose(); _probNodes.Dispose(); _probChoices.Dispose(); _uncompressedHeader.Dispose();
        _compressedLen.Dispose(); _uncompressedLen.Dispose(); _tileLen.Dispose(); _frameLen.Dispose();
        _src?.Dispose(); _tile?.Dispose(); _mi?.Dispose(); _sb?.Dispose(); _dq?.Dispose(); _scratch?.Dispose(); _levels?.Dispose(); _mvs?.Dispose();
        _mvsB?.Dispose(); _mvs8?.Dispose(); _leafCosts?.Dispose(); _intraFound?.Dispose(); _activity?.Dispose(); _filters?.Dispose(); _refChoices?.Dispose(); _mvsTried?.Dispose(); _vectorsByReference?.Dispose(); _compoundFound?.Dispose(); _half?.Dispose(); _quarter?.Dispose(); _leafPred?.Dispose(); _nearest?.Dispose(); _slotCounts?.Dispose();
        _boolCoder?.Dispose();
        _serialCoder?.Dispose();
        _filter?.Dispose();
        _stageY.Dispose(); _stageU.Dispose(); _stageV.Dispose(); _stageOut.Dispose();
    }
}

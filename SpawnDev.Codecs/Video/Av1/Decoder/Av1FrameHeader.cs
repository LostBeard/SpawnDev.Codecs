// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (AV1 specification,
// libaom: BSD-2-Clause + AV1 Patent License 1.0).
//
// The AV1 frame header and the reference state it reads and writes (AV1 spec sections 5.9 and 7.20, 7.21; libaom
// read_uncompressed_header in av1/decoder/decodeframe.c). Host-side metadata only: everything a frame's kernels need as
// scalars. What the reference frames carry as BULK data (pixels, CDFs, segment ids, motion field) lives on the accelerator,
// indexed by the same slot numbers.

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>AV1 frame types.</summary>
public enum Av1FrameType
{
    /// <summary>KEY_FRAME.</summary>
    Key = 0,
    /// <summary>INTER_FRAME.</summary>
    Inter = 1,
    /// <summary>INTRA_ONLY_FRAME.</summary>
    IntraOnly = 2,
    /// <summary>SWITCH_FRAME.</summary>
    Switch = 3,
}

/// <summary>Film grain parameters (spec 5.9.30); also what a reference slot saves for load_grain_params.</summary>
public sealed class Av1FilmGrainParams
{
    /// <summary>apply_grain.</summary>
    public bool ApplyGrain;
    /// <summary>grain_seed.</summary>
    public int GrainSeed;
    /// <summary>update_grain.</summary>
    public bool UpdateGrain;
    /// <summary>num_y_points and the points (value, scaling).</summary>
    public int NumYPoints;
    /// <summary>point_y_value.</summary>
    public int[] PointYValue = new int[16];
    /// <summary>point_y_scaling.</summary>
    public int[] PointYScaling = new int[16];
    /// <summary>chroma_scaling_from_luma.</summary>
    public bool ChromaScalingFromLuma;
    /// <summary>num_cb_points.</summary>
    public int NumCbPoints;
    /// <summary>point_cb_value.</summary>
    public int[] PointCbValue = new int[16];
    /// <summary>point_cb_scaling.</summary>
    public int[] PointCbScaling = new int[16];
    /// <summary>num_cr_points.</summary>
    public int NumCrPoints;
    /// <summary>point_cr_value.</summary>
    public int[] PointCrValue = new int[16];
    /// <summary>point_cr_scaling.</summary>
    public int[] PointCrScaling = new int[16];
    /// <summary>grain_scaling_minus_8.</summary>
    public int GrainScalingMinus8;
    /// <summary>ar_coeff_lag.</summary>
    public int ArCoeffLag;
    /// <summary>ar_coeffs_y_plus_128.</summary>
    public int[] ArCoeffsYPlus128 = new int[24];
    /// <summary>ar_coeffs_cb_plus_128.</summary>
    public int[] ArCoeffsCbPlus128 = new int[25];
    /// <summary>ar_coeffs_cr_plus_128.</summary>
    public int[] ArCoeffsCrPlus128 = new int[25];
    /// <summary>ar_coeff_shift_minus_6.</summary>
    public int ArCoeffShiftMinus6;
    /// <summary>grain_scale_shift.</summary>
    public int GrainScaleShift;
    /// <summary>cb_mult, cb_luma_mult, cb_offset.</summary>
    public int CbMult, CbLumaMult, CbOffset;
    /// <summary>cr_mult, cr_luma_mult, cr_offset.</summary>
    public int CrMult, CrLumaMult, CrOffset;
    /// <summary>overlap_flag.</summary>
    public bool OverlapFlag;
    /// <summary>clip_to_restricted_range.</summary>
    public bool ClipToRestrictedRange;

    /// <summary>A deep copy.</summary>
    public Av1FilmGrainParams Clone()
    {
        var c = (Av1FilmGrainParams)MemberwiseClone();
        c.PointYValue = (int[])PointYValue.Clone(); c.PointYScaling = (int[])PointYScaling.Clone();
        c.PointCbValue = (int[])PointCbValue.Clone(); c.PointCbScaling = (int[])PointCbScaling.Clone();
        c.PointCrValue = (int[])PointCrValue.Clone(); c.PointCrScaling = (int[])PointCrScaling.Clone();
        c.ArCoeffsYPlus128 = (int[])ArCoeffsYPlus128.Clone();
        c.ArCoeffsCbPlus128 = (int[])ArCoeffsCbPlus128.Clone();
        c.ArCoeffsCrPlus128 = (int[])ArCoeffsCrPlus128.Clone();
        return c;
    }
}

/// <summary>Everything the uncompressed header of one frame says (names follow the AV1 specification).</summary>
public sealed class Av1FrameHeader
{
    /// <summary>Constants.</summary>
    public const int NumRefFrames = 8, RefsPerFrame = 7, PrimaryRefNone = 7, MaxSegments = 8, SegLvlMax = 8;
    /// <summary>Reference frame names (INTRA_FRAME .. ALTREF_FRAME).</summary>
    public const int IntraFrame = 0, LastFrame = 1, Last2Frame = 2, Last3Frame = 3, GoldenFrame = 4, BwdrefFrame = 5,
        Altref2Frame = 6, AltrefFrame = 7;
    /// <summary>Global motion types.</summary>
    public const int Identity = 0, Translation = 1, Rotzoom = 2, Affine = 3;
    /// <summary>WARPEDMODEL_PREC_BITS.</summary>
    public const int WarpedModelPrecBits = 16;

    /// <summary>The OBU extension's layer ids of this frame.</summary>
    public int TemporalId, SpatialId;

    /// <summary>show_existing_frame and frame_to_show_map_idx.</summary>
    public bool ShowExistingFrame;
    /// <summary>frame_to_show_map_idx.</summary>
    public int FrameToShowMapIdx;
    /// <summary>frame_type.</summary>
    public Av1FrameType FrameType;
    /// <summary>FrameIsIntra.</summary>
    public bool FrameIsIntra;
    /// <summary>show_frame, showable_frame, error_resilient_mode.</summary>
    public bool ShowFrame, ShowableFrame, ErrorResilientMode;
    /// <summary>disable_cdf_update, allow_screen_content_tools, force_integer_mv.</summary>
    public bool DisableCdfUpdate, AllowScreenContentTools, ForceIntegerMv;
    /// <summary>current_frame_id.</summary>
    public int CurrentFrameId;
    /// <summary>frame_size_override_flag.</summary>
    public bool FrameSizeOverrideFlag;
    /// <summary>order_hint (OrderHint).</summary>
    public int OrderHint;
    /// <summary>primary_ref_frame.</summary>
    public int PrimaryRefFrame = PrimaryRefNone;
    /// <summary>refresh_frame_flags.</summary>
    public int RefreshFrameFlags;
    /// <summary>ref_frame_idx[0..6] (LAST .. ALTREF).</summary>
    public int[] RefFrameIdx = new int[RefsPerFrame];
    /// <summary>OrderHints[INTRA .. ALTREF].</summary>
    public int[] OrderHints = new int[NumRefFrames];
    /// <summary>RefFrameSignBias[INTRA .. ALTREF].</summary>
    public int[] RefFrameSignBias = new int[NumRefFrames];

    /// <summary>Frame size: FrameWidth / FrameHeight (coded, after superres downscale), UpscaledWidth, render size.</summary>
    public int FrameWidth, FrameHeight, UpscaledWidth, RenderWidth, RenderHeight;
    /// <summary>use_superres and SuperresDenom (8 = none).</summary>
    public bool UseSuperres;
    /// <summary>SuperresDenom.</summary>
    public int SuperresDenom = 8;
    /// <summary>MiCols, MiRows (4x4 units, rounded up to 8x8).</summary>
    public int MiCols, MiRows;

    /// <summary>allow_intrabc, allow_high_precision_mv, use_ref_frame_mvs, is_motion_mode_switchable.</summary>
    public bool AllowIntrabc, AllowHighPrecisionMv, UseRefFrameMvs, IsMotionModeSwitchable;
    /// <summary>interpolation_filter (0..3, 4 = SWITCHABLE).</summary>
    public int InterpolationFilter;
    /// <summary>disable_frame_end_update_cdf.</summary>
    public bool DisableFrameEndUpdateCdf;

    /// <summary>Tile info.</summary>
    public int TileCols, TileRows, TileColsLog2, TileRowsLog2, ContextUpdateTileId, TileSizeBytes;
    /// <summary>MiColStarts[0..TileCols], MiRowStarts[0..TileRows].</summary>
    public int[] MiColStarts = Array.Empty<int>(), MiRowStarts = Array.Empty<int>();

    /// <summary>Quantization params.</summary>
    public int BaseQIdx, DeltaQYDc, DeltaQUDc, DeltaQUAc, DeltaQVDc, DeltaQVAc;
    /// <summary>using_qmatrix and the levels.</summary>
    public bool UsingQmatrix;
    /// <summary>qm_y, qm_u, qm_v.</summary>
    public int QmY, QmU, QmV;

    /// <summary>Segmentation params.</summary>
    public bool SegmentationEnabled, SegmentationUpdateMap, SegmentationTemporalUpdate, SegmentationUpdateData;
    /// <summary>FeatureEnabled[segment, feature].</summary>
    public bool[,] FeatureEnabled = new bool[MaxSegments, SegLvlMax];
    /// <summary>FeatureData[segment, feature].</summary>
    public int[,] FeatureData = new int[MaxSegments, SegLvlMax];
    /// <summary>SegIdPreSkip, LastActiveSegId.</summary>
    public bool SegIdPreSkip;
    /// <summary>LastActiveSegId.</summary>
    public int LastActiveSegId;

    /// <summary>delta_q / delta_lf params.</summary>
    public bool DeltaQPresent, DeltaLfPresent, DeltaLfMulti;
    /// <summary>delta_q_res, delta_lf_res.</summary>
    public int DeltaQRes, DeltaLfRes;

    /// <summary>CodedLossless, AllLossless, LosslessArray[segment].</summary>
    public bool CodedLossless, AllLossless;
    /// <summary>LosslessArray.</summary>
    public bool[] LosslessArray = new bool[MaxSegments];
    /// <summary>SegQMLevel[plane, segment].</summary>
    public int[,] SegQmLevel = new int[3, MaxSegments];

    /// <summary>Loop filter params.</summary>
    public int[] LoopFilterLevel = new int[4];
    /// <summary>loop_filter_sharpness.</summary>
    public int LoopFilterSharpness;
    /// <summary>loop_filter_delta_enabled, loop_filter_delta_update.</summary>
    public bool LoopFilterDeltaEnabled, LoopFilterDeltaUpdate;
    /// <summary>loop_filter_ref_deltas[INTRA .. ALTREF].</summary>
    public int[] LoopFilterRefDeltas = new int[NumRefFrames];
    /// <summary>loop_filter_mode_deltas[0..1].</summary>
    public int[] LoopFilterModeDeltas = new int[2];

    /// <summary>CDEF params.</summary>
    public int CdefDamping = 3, CdefBits;
    /// <summary>cdef_y_pri_strength etc. (8 entries each).</summary>
    public int[] CdefYPriStrength = new int[8], CdefYSecStrength = new int[8], CdefUvPriStrength = new int[8], CdefUvSecStrength = new int[8];

    /// <summary>Loop restoration: FrameRestorationType[plane] (0 NONE, 1 WIENER, 2 SGRPROJ, 3 SWITCHABLE), LoopRestorationSize[plane].</summary>
    public int[] FrameRestorationType = new int[3], LoopRestorationSize = new int[3];
    /// <summary>UsesLr.</summary>
    public bool UsesLr;

    /// <summary>TxMode (0 ONLY_4X4, 1 TX_MODE_LARGEST, 2 TX_MODE_SELECT).</summary>
    public int TxMode;
    /// <summary>reference_select.</summary>
    public bool ReferenceSelect;
    /// <summary>skip_mode_present and SkipModeFrame[0..1].</summary>
    public bool SkipModePresent;
    /// <summary>SkipModeFrame.</summary>
    public int[] SkipModeFrame = new int[2];
    /// <summary>allow_warped_motion, reduced_tx_set.</summary>
    public bool AllowWarpedMotion, ReducedTxSet;
    /// <summary>GmType[ref], gm_params[ref][0..5].</summary>
    public int[] GmType = new int[NumRefFrames];
    /// <summary>gm_params.</summary>
    public int[,] GmParams = new int[NumRefFrames, 6];
    /// <summary>Film grain params of this frame.</summary>
    public Av1FilmGrainParams FilmGrain = new();

    /// <summary>Byte offset of the tile data in the OBU payload that held the header (Frame OBU), after byte alignment.</summary>
    public int HeaderBytes;
}

/// <summary>What a reference slot remembers about the frame stored in it (spec 7.20 reference frame update).</summary>
public sealed class Av1RefSlot
{
    /// <summary>RefValid.</summary>
    public bool Valid;
    /// <summary>RefFrameId, RefFrameType, RefOrderHint.</summary>
    public int FrameId, OrderHint;
    /// <summary>RefFrameType.</summary>
    public Av1FrameType FrameType;
    /// <summary>Sizes.</summary>
    public int UpscaledWidth, FrameWidth, FrameHeight, RenderWidth, RenderHeight, MiCols, MiRows;
    /// <summary>RefBitDepth, RefSubsamplingX / Y.</summary>
    public int BitDepth, SubsamplingX, SubsamplingY;
    /// <summary>RefShowableFrame.</summary>
    public bool Showable;
    /// <summary>SavedOrderHints[INTRA .. ALTREF].</summary>
    public int[] SavedOrderHints = new int[Av1FrameHeader.NumRefFrames];
    /// <summary>SavedGmParams.</summary>
    public int[,] SavedGmParams = DefaultGmParams();
    /// <summary>Saved loop filter deltas.</summary>
    public int[] LoopFilterRefDeltas = Av1FrameHeaderReader.DefaultRefDeltas(), LoopFilterModeDeltas = new int[2];
    /// <summary>Saved segmentation features.</summary>
    public bool[,] FeatureEnabled = new bool[Av1FrameHeader.MaxSegments, Av1FrameHeader.SegLvlMax];
    /// <summary>Saved segmentation feature data.</summary>
    public int[,] FeatureData = new int[Av1FrameHeader.MaxSegments, Av1FrameHeader.SegLvlMax];
    /// <summary>Saved film grain params.</summary>
    public Av1FilmGrainParams FilmGrain = new();

    internal static int[,] DefaultGmParams()
    {
        var g = new int[Av1FrameHeader.NumRefFrames, 6];
        for (int r = 0; r < Av1FrameHeader.NumRefFrames; r++)
            for (int i = 0; i < 6; i++) g[r, i] = i % 3 == 2 ? 1 << Av1FrameHeader.WarpedModelPrecBits : 0;
        return g;
    }
}

/// <summary>The decoder's frame-header state across frames: the 8 reference slots and the frame id.</summary>
public sealed class Av1ReferenceState
{
    /// <summary>The reference slots.</summary>
    public readonly Av1RefSlot[] Slots = new Av1RefSlot[Av1FrameHeader.NumRefFrames];
    /// <summary>current_frame_id of the last frame.</summary>
    public int CurrentFrameId;
    /// <summary>OrderHints[INTRA .. ALTREF] as the last frame left them (intra-only frames keep them).</summary>
    public int[] OrderHints = new int[Av1FrameHeader.NumRefFrames];

    /// <summary>Empty state.</summary>
    public Av1ReferenceState() { for (int i = 0; i < Slots.Length; i++) Slots[i] = new Av1RefSlot(); }
}

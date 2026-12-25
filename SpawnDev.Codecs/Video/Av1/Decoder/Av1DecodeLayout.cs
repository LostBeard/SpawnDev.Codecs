// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Device-side layouts of the AV1 decoder (Plans/PLAN-AV1-Decoder.md, phase 2): the frame meta int block the host fills from
// Av1FrameHeader once per frame, the per-4x4 mode-info grid the parse kernel writes and every later kernel reads, the per-tile
// parse state, and the transform-block records the reconstruction pass walks in decode order. A kernel and the host cannot
// disagree about a slot because both use these names.

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Slots of the frame meta int block (one per frame).</summary>
internal static class Av1FrameMeta
{
    public const int MiCols = 0, MiRows = 1, MiStride = 2;
    public const int Sb128 = 3;              // 1: 128x128 superblocks
    public const int MibSizeLog2 = 4;        // 4 (64x64) or 5 (128x128)
    public const int NumPlanes = 5, SsX = 6, SsY = 7, BitDepth = 8;
    public const int TxMode = 9;             // 0 ONLY_4X4, 1 LARGEST, 2 SELECT
    public const int ReducedTxSet = 10;
    public const int AllowScreenContentTools = 11;
    public const int AllowIntrabc = 12;
    public const int EnableFilterIntra = 13;
    public const int UpdateCdf = 14;         // !disable_cdf_update
    public const int CodedLossless = 15;
    public const int FrameIsIntra = 16;
    public const int BaseQIdx = 17;
    public const int DeltaQYDc = 18, DeltaQUDc = 19, DeltaQUAc = 20, DeltaQVDc = 21, DeltaQVAc = 22;
    public const int UsingQmatrix = 23, QmY = 24, QmU = 25, QmV = 26;
    public const int SegEnabled = 27, SegUpdateMap = 28, SegTemporalUpdate = 29, SegIdPreSkip = 30, LastActiveSegId = 31;
    public const int SegFeatureMask = 32;    // 8: bit j = feature j enabled for segment i
    public const int SegFeatureData = 40;    // 64: [segment * 8 + feature]
    public const int Lossless = 104;         // 8: LosslessArray[segment]
    public const int SegQIndex = 112;        // 8: get_qindex(1, segment) (ignoring delta q)
    public const int CdefBits = 120;
    public const int DeltaQPresent = 121, DeltaQRes = 122;   // DeltaQRes as 1 << delta_q_res
    public const int DeltaLfPresent = 123, DeltaLfRes = 124, DeltaLfMulti = 125;
    public const int LrType = 126;           // 3: 0 NONE, 1 WIENER, 2 SGRPROJ, 3 SWITCHABLE
    public const int LrUnitSize = 129;       // 3: in pixels of that plane
    public const int LrUnitCols = 132;       // 3: restoration units across the (upscaled) plane
    public const int LrUnitRows = 135;       // 3
    public const int UseSuperres = 138, SuperresDenom = 139;
    public const int QCtx = 140;             // coefficient CDF q context of the frame
    public const int TileCols = 141, TileRows = 142, TileColsLog2 = 143, TileRowsLog2 = 144;
    public const int MiColStarts = 145;      // 65
    public const int MiRowStarts = 210;      // 65
    public const int ContextUpdateTileId = 275;
    public const int Error = 276;            // first error any tile hit (Av1DecodeError)
    // Regions of the state buffer (int offsets), set by the host for the frame's size.
    public const int PalettePoolAt = 277;    // 24 ints (8 Y, 8 U, 8 V colors) per 8x8 position, where a block's is: Av1ParseKernels.PaletteAt
    public const int ColorMapAt = 278;       // 2 planes (Y, then the UV map), an int per pixel, whole 64x64 areas each (Av1ParseKernels.ColorMapSide)
    public const int LrUnitsAt = 279;        // 3: per plane, Av1LrUnit records (LrUnitCols x LrUnitRows)
    public const int TileStateAt = 282;      // Av1TileState.Stride ints per tile
    public const int AboveAt = 283;          // above contexts (Av1Above), per tile column range by mi col
    public const int LeftAt = 284;           // left contexts (Av1Left), Av1Left.Stride per tile
    // reconstruction
    public const int PlaneAt = 288;          // 3: each plane's first pixel in the frame buffer (ints, one per sample)
    public const int PlaneStride = 291;      // 3
    public const int EnableIntraEdgeFilter = 294;
    public const int FrameWidth = 295, FrameHeight = 296;   // the coded (downscaled) size
    // deblocking
    public const int LfLevel = 300;          // 4: Y vertical edges, Y horizontal, U, V
    public const int LfSharpness = 304, LfDeltaEnabled = 305;
    public const int LfRefDeltas = 306;      // 8
    public const int LfModeDeltas = 314;     // 2
    // CDEF (secondary strengths as libaom uses them: 3 coded means 4)
    public const int CdefDamping = 320;
    public const int CdefYPri = 321, CdefYSec = 329, CdefUvPri = 337, CdefUvSec = 345;   // 8 each
    public const int UpscaledWidth = 360;    // superres_upscaled_width (= FrameWidth without superres)
    // inter frames (phase 4)
    public const int EnableOrderHint = 368, OrderHintBits = 369, CurOrderHint = 370;
    public const int RefOrderHint = 371;     // 8: by reference frame (LAST_FRAME 1 .. ALTREF_FRAME 7)
    public const int RefSignBias = 379;      // 8
    public const int GmType = 387;           // 8: TransformationType of each reference's global motion
    public const int GmParams = 395;         // 8 x 6: wmmat
    public const int AllowHp = 443, ForceIntegerMv = 444, AllowRefFrameMvs = 445;
    public const int TplAt = 446;            // the projected motion field (av1_setup_motion_field): per 8x8, mfmv0 + ref offset
    public const int SkipModeFlag = 448, SkipModeRef0 = 449, SkipModeRef1 = 450;
    public const int ReferenceMode = 451;    // 0 SINGLE_REFERENCE, 2 REFERENCE_MODE_SELECT
    public const int InterpFilterFrame = 452; // the frame's interpolation filter (4 SWITCHABLE)
    public const int EnableDualFilter = 453, EnableInterintra = 454, EnableMaskedCompound = 455, EnableDistWtd = 456;
    public const int SwitchableMotionMode = 457, AllowWarpedMotion = 458;
    public const int PrevSegMapAt = 459;     // the primary reference's segmentation map (-1: none), MiRows x MiCols
    public const int SegMapAt = 460;         // this frame's segmentation map
    public const int RefScaled = 461;        // 8: the reference is scaled (av1_is_scaled)
    public const int SeqEnableRefFrameMvs = 469;
    public const int RefFrameSide = 470;     // 8: av1_calculate_ref_frame_side
    public const int MvsAt = 478;            // this frame's motion vectors per 8x8 (av1_copy_frame_mvs): mv, ref_frame
    // inter prediction: each reference frame's planes in the reference pool, [rf * 3 + plane], and its scale factors
    public const int RefPlaneAt = 480;       // 24: first sample in the pool
    public const int RefPlaneStride = 504;   // 24
    public const int RefPlaneW = 528;        // 24: crop width (the reference's upscaled width), subsampled
    public const int RefPlaneH = 552;        // 24: crop height, subsampled
    public const int RefScaleX = 576;        // 8: x_scale_fp (REF_NO_SCALE 1 << 14 = unscaled)
    public const int RefScaleY = 584;        // 8
    public const int RefStepX = 592;         // 8: x_step_q4 (1/1024 sample)
    public const int RefStepY = 600;         // 8
    public const int GmWarp = 608;           // 8 x Av1Warp.WarpInts: each reference's global motion model + shear (valid)
    public const int WarpAt = 696;           // the local warp models: Av1Warp.WarpInts per mode-info cell (a block's origin)
    public const int Size = 704;
}

/// <summary>Errors the kernels store in <see cref="Av1FrameMeta.Error"/>.</summary>
internal static class Av1DecodeError
{
    public const int None = 0;
    public const int TileTruncated = 1;      // the symbol decoder needed bytes past its tile
    public const int BadPartition = 2;       // a partition invalid for the block size / subsampling
    public const int BadSegmentId = 3;
    public const int StackOverflow = 4;      // partition recursion deeper than the explicit stack
    public const int Unsupported = 5;        // a tool this build does not decode yet (inter, intrabc ...)
}

/// <summary>Per-4x4 mode-info cell (int fields; every 4x4 unit of a block holds the block's values).</summary>
internal static class Av1Mi
{
    public const int Stride = 32;
    public const int BSize = 0;              // BLOCK_SIZE (+1, so 0 = not yet decoded)
    public const int YMode = 1;
    public const int UvMode = 2;
    public const int Segment = 3;
    public const int Skip = 4;               // skip_txfm
    public const int TxSize = 5;
    public const int AngleDelta = 6;         // y + 3 | (uv + 3) << 4
    public const int Cfl = 7;                // cfl_alpha_idx | joint sign << 8
    public const int PaletteSize = 8;        // y | uv << 8
    public const int FilterIntra = 9;        // use | mode << 1
    public const int RefFrame = 10;          // ref_frame[0] (INTRA_FRAME 0, LAST_FRAME 1 ..)
    public const int CdefStrength = 11;      // per 64x64: stored in that unit's first cell, -1 = not coded
    public const int QIndex = 12;            // current_qindex
    public const int DeltaLf = 13;           // delta_lf_from_base, or the 4 multi deltas packed as 4 x 8-bit two's complement
    public const int TxSkip = 14;            // luma all-zero flag of this 4x4's transform block (tx_skip)
    public const int TxType = 15;            // luma tx type of the transform block covering this 4x4 (tx_type_map)
    public const int Origin = 16;            // the block's top-left: mi_row << 16 | mi_col
    public const int Partition = 17;         // the partition the block came from (mbmi->partition)
    public const int RefFrame1 = 18;         // ref_frame[1]: NONE_FRAME -1, INTRA_FRAME 0 (inter-intra), or a second reference
    public const int Mv0 = 19, Mv1 = 20;     // int_mv (row low 16 bits, col high 16)
    public const int InterpFilter = 21;      // interp_filters.as_int: y_filter | x_filter << 16
    public const int MotionMode = 22;
    public const int SkipMode = 23;
    public const int CompType = 24;          // interinter_comp: type | wedge_index << 4 | wedge_sign << 8 | mask_type << 9
    public const int CompIdx = 25;           // compound_idx | comp_group_idx << 1
    public const int InterIntra = 26;        // interintra_mode | use_wedge << 4 | wedge_index << 5
    public const int SegPredicted = 27;      // seg_id_predicted
    public const int InterTxSize = 28;       // inter_tx_size: the (var-tx) transform size covering this 4x4
    public const int IntraBc = 29;           // use_intrabc (an intra-frame block copied from the frame itself; Mv0 = its DV)
    public const int RefMvIdx = 30;          // the encoder's only: ref_mv_idx, which entry of the vector stack NEWMV / NEARMV take
    public const int CdefCode = 31;          // the encoder's only: 1 + the CDEF strength index, on the block that codes it for its 64x64 unit; else 0
}

/// <summary>Per-tile parse state (int buffer, <see cref="Stride"/> per tile).</summary>
internal static class Av1TileState
{
    public const int Decoder = 0;            // Av1RangeDecoderGpuState.StateInts
    public const int MiRowStart = 8, MiRowEnd = 9, MiColStart = 10, MiColEnd = 11;
    public const int SbRow = 12, SbCol = 13; // the next superblock to parse
    public const int Done = 14;
    public const int TxCount = 15;           // transform blocks recorded so far
    public const int CurrentQIndex = 16;     // xd->current_base_qindex
    public const int DeltaLfFromBase = 17;
    public const int DeltaLfMulti = 18;      // 4
    public const int LrRefs = 22;            // 3 planes x 8: Wiener v0..2, h0..2, sgrproj xqd0, xqd1 (the reference filters)
    public const int DataOffset = 46, DataLength = 47;   // the tile's bytes in the data buffer (host)
    public const int CoefBase = 48;          // the tile's region of the coefficient buffer (host)
    public const int CoefCount = 49;         // coefficient ints used so far
    public const int TxBase = 50;            // the tile's first transform record (host)
    public const int ReconCursor = 51;       // the next transform record to reconstruct
    public const int Stride = 56;
}

/// <summary>A transform block in decode order (int records, <see cref="Stride"/> each), for reconstruction.</summary>
internal static class Av1TxRec
{
    public const int Stride = 4;
    public const int PlaneRowCol = 0;        // plane | (row4 << 2) | (col4 << 17): position in 4x4 units of that plane
    public const int SizeType = 1;           // tx size | tx type << 8 | NonZero | Valid | Lossless
    public const int NonZero = 1 << 16;      // eob > 0: a residual
    public const int Valid = 1 << 17;        // a record (the buffer is zeroed per frame)
    public const int Lossless = 1 << 18;     // the segment is lossless: the 4x4 Walsh-Hadamard
    public const int BlockPred = 1 << 19;    // not a transform block: an inter-intra block's plane (its intra part, blended)
    public const int Mi = 2;                 // the block's mode-info cell (mi_row * stride + mi_col of its top-left)
    public const int Eob = 3;                // where its coefficients are (the residual, once it is reconstructed); -1: none
}

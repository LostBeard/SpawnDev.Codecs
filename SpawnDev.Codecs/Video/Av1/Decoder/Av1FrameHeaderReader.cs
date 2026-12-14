// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (AV1 specification,
// libaom: BSD-2-Clause + AV1 Patent License 1.0).
//
// AV1 uncompressed_header (spec 5.9.2 - 5.9.31) and the reference frame update process (7.20), complete: show-existing,
// frame ids, frame size with refs, superres, render size, intrabc, frame_refs_short_signaling (set_frame_refs, 7.8),
// interpolation filter, order hints and sign biases, primary reference loading (load_previous / setup_past_independence),
// tile info (uniform and explicit), quantizer with delta q and quantizer matrices, segmentation, delta q / lf, lossless,
// loop filter with deltas, CDEF, loop restoration, tx mode, reference select, skip mode, warped motion, reduced tx set,
// global motion (subexponential coding against the primary reference), and film grain (with load_grain_params). Host
// side: this is metadata, read once per frame header.

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Reads AV1 frame headers against the running reference state.</summary>
public static class Av1FrameHeaderReader
{
    private static readonly int[] FeatureBits = { 8, 6, 6, 6, 6, 3, 0, 0 };
    private static readonly int[] FeatureMax = { 255, 63, 63, 63, 63, 7, 0, 0 };
    private static readonly bool[] FeatureSigned = { true, true, true, true, true, false, false, false };
    private static readonly int[] RemapLrType = { 0, 3, 1, 2 };   // lr_type -> NONE, SWITCHABLE, WIENER, SGRPROJ

    /// <summary>loop_filter_ref_deltas after setup_past_independence: INTRA 1, LAST* 0, GOLDEN -1, BWDREF 0, ALTREF2 / ALTREF -1.</summary>
    public static int[] DefaultRefDeltas() => new[] { 1, 0, 0, 0, -1, 0, -1, -1 };

    /// <summary>
    /// Read one uncompressed header. <paramref name="br"/> is positioned at the start of a Frame / Frame Header OBU payload.
    /// The reference state is read (refs, order hints, saved parameters) but not updated: call
    /// <see cref="UpdateReferences"/> once the frame is decoded.
    /// </summary>
    public static Av1FrameHeader Read(ref Av1BitReader br, Av1SequenceHeader sh, Av1ReferenceState st, int temporalId, int spatialId)
    {
        var fh = new Av1FrameHeader { TemporalId = temporalId, SpatialId = spatialId };
        int idLen = sh.FrameIdNumbersPresent ? sh.FrameIdLengthMinus7 + 7 : 0;
        const int allFrames = (1 << Av1FrameHeader.NumRefFrames) - 1;
        int orderHintBits = sh.OrderHintBits;

        if (sh.ReducedStillPictureHeader)
        {
            fh.ShowExistingFrame = false;
            fh.FrameType = Av1FrameType.Key;
            fh.FrameIsIntra = true;
            fh.ShowFrame = true;
            fh.ShowableFrame = false;
            fh.ErrorResilientMode = true;
        }
        else
        {
            fh.ShowExistingFrame = br.ReadFlag();
            if (fh.ShowExistingFrame)
            {
                fh.FrameToShowMapIdx = (int)br.ReadBits(3);
                if (sh.DecoderModelInfoPresent && !sh.EqualPictureInterval)
                    br.ReadBits(sh.FramePresentationTimeLengthMinus1 + 1);           // frame_presentation_time
                fh.RefreshFrameFlags = 0;
                if (sh.FrameIdNumbersPresent) br.ReadBits(idLen);                    // display_frame_id
                var shown = st.Slots[fh.FrameToShowMapIdx];
                fh.FrameType = shown.FrameType;
                if (fh.FrameType == Av1FrameType.Key) fh.RefreshFrameFlags = allFrames;
                if (sh.FilmGrainParamsPresent) fh.FilmGrain = shown.FilmGrain.Clone();
                fh.UpscaledWidth = shown.UpscaledWidth; fh.FrameWidth = shown.FrameWidth; fh.FrameHeight = shown.FrameHeight;
                fh.RenderWidth = shown.RenderWidth; fh.RenderHeight = shown.RenderHeight;
                fh.MiCols = shown.MiCols; fh.MiRows = shown.MiRows;
                fh.OrderHint = shown.OrderHint;
                fh.ShowFrame = true;
                fh.FrameIsIntra = fh.FrameType is Av1FrameType.Key or Av1FrameType.IntraOnly;
                return fh;
            }
            fh.FrameType = (Av1FrameType)br.ReadBits(2);
            fh.FrameIsIntra = fh.FrameType is Av1FrameType.IntraOnly or Av1FrameType.Key;
            fh.ShowFrame = br.ReadFlag();
            if (fh.ShowFrame && sh.DecoderModelInfoPresent && !sh.EqualPictureInterval)
                br.ReadBits(sh.FramePresentationTimeLengthMinus1 + 1);               // temporal_point_info
            if (fh.ShowFrame) fh.ShowableFrame = fh.FrameType != Av1FrameType.Key;
            else fh.ShowableFrame = br.ReadFlag();
            if (fh.FrameType == Av1FrameType.Switch || (fh.FrameType == Av1FrameType.Key && fh.ShowFrame)) fh.ErrorResilientMode = true;
            else fh.ErrorResilientMode = br.ReadFlag();
        }

        // A shown key frame invalidates every reference (its own refresh refills them).
        bool keyShown = fh.FrameType == Av1FrameType.Key && fh.ShowFrame;
        fh.OrderHints = (int[])st.OrderHints.Clone();
        if (keyShown) for (int i = Av1FrameHeader.LastFrame; i <= Av1FrameHeader.AltrefFrame; i++) fh.OrderHints[i] = 0;
        var refValid = new bool[Av1FrameHeader.NumRefFrames];
        var refOrderHint = new int[Av1FrameHeader.NumRefFrames];
        for (int i = 0; i < refValid.Length; i++)
        {
            refValid[i] = !keyShown && st.Slots[i].Valid;
            refOrderHint[i] = keyShown ? 0 : st.Slots[i].OrderHint;
        }

        fh.DisableCdfUpdate = br.ReadFlag();
        if (sh.SeqForceScreenContentTools == 2) fh.AllowScreenContentTools = br.ReadFlag();
        else fh.AllowScreenContentTools = sh.SeqForceScreenContentTools != 0;
        if (fh.AllowScreenContentTools)
        {
            if (sh.SeqForceIntegerMv == 2) fh.ForceIntegerMv = br.ReadFlag();
            else fh.ForceIntegerMv = sh.SeqForceIntegerMv != 0;
        }
        if (fh.FrameIsIntra) fh.ForceIntegerMv = true;

        if (sh.FrameIdNumbersPresent)
        {
            fh.CurrentFrameId = (int)br.ReadBits(idLen);
            // mark_ref_frames
            int diffLen = sh.DeltaFrameIdLengthMinus2 + 2;
            for (int i = 0; i < Av1FrameHeader.NumRefFrames; i++)
            {
                int rid = st.Slots[i].FrameId;
                if (fh.CurrentFrameId > (1 << diffLen))
                {
                    if (rid > fh.CurrentFrameId || rid < fh.CurrentFrameId - (1 << diffLen)) refValid[i] = false;
                }
                else if (rid > fh.CurrentFrameId && rid < (1 << idLen) + fh.CurrentFrameId - (1 << diffLen))
                {
                    refValid[i] = false;
                }
            }
        }

        if (fh.FrameType == Av1FrameType.Switch) fh.FrameSizeOverrideFlag = true;
        else if (sh.ReducedStillPictureHeader) fh.FrameSizeOverrideFlag = false;
        else fh.FrameSizeOverrideFlag = br.ReadFlag();

        fh.OrderHint = (int)br.ReadBits(orderHintBits);
        if (fh.FrameIsIntra || fh.ErrorResilientMode) fh.PrimaryRefFrame = Av1FrameHeader.PrimaryRefNone;
        else fh.PrimaryRefFrame = (int)br.ReadBits(3);

        if (sh.DecoderModelInfoPresent)
        {
            bool bufferRemovalTimePresent = br.ReadFlag();
            if (bufferRemovalTimePresent)
            {
                for (int op = 0; op < sh.OperatingPointIdc.Length; op++)
                {
                    if (!sh.DecoderModelPresentForOp[op]) continue;
                    int idc = sh.OperatingPointIdc[op];
                    bool inTemporal = ((idc >> temporalId) & 1) != 0;
                    bool inSpatial = ((idc >> (spatialId + 8)) & 1) != 0;
                    if (idc == 0 || (inTemporal && inSpatial)) br.ReadBits(sh.BufferRemovalTimeLengthMinus1 + 1);
                }
            }
        }

        if (fh.FrameType == Av1FrameType.Switch || keyShown) fh.RefreshFrameFlags = allFrames;
        else fh.RefreshFrameFlags = (int)br.ReadBits(8);

        if ((!fh.FrameIsIntra || fh.RefreshFrameFlags != allFrames) && fh.ErrorResilientMode && sh.EnableOrderHint)
        {
            for (int i = 0; i < Av1FrameHeader.NumRefFrames; i++)
            {
                int roh = (int)br.ReadBits(orderHintBits);
                if (roh != refOrderHint[i] || !refValid[i])
                {
                    // spec 5.9.2 / 7.20: the slot now holds an invalid frame with this order hint (libaom: a grey frame).
                    // This changes the stream's state at once, as in the spec.
                    refOrderHint[i] = roh;
                    refValid[i] = false;
                    st.Slots[i] = new Av1RefSlot { Valid = false, OrderHint = roh };
                }
            }
        }

        if (fh.FrameIsIntra)
        {
            ReadFrameSize(ref br, sh, fh);
            ReadRenderSize(ref br, fh);
            if (fh.AllowScreenContentTools && fh.UpscaledWidth == fh.FrameWidth) fh.AllowIntrabc = br.ReadFlag();
        }
        else
        {
            bool shortSignaling = false;
            if (sh.EnableOrderHint)
            {
                shortSignaling = br.ReadFlag();
                if (shortSignaling)
                {
                    int lastIdx = (int)br.ReadBits(3);
                    int goldIdx = (int)br.ReadBits(3);
                    SetFrameRefs(fh, sh, refOrderHint, lastIdx, goldIdx);
                }
            }
            for (int i = 0; i < Av1FrameHeader.RefsPerFrame; i++)
            {
                if (!shortSignaling) fh.RefFrameIdx[i] = (int)br.ReadBits(3);
                if (sh.FrameIdNumbersPresent) br.ReadBits(sh.DeltaFrameIdLengthMinus2 + 2);   // delta_frame_id_minus_1
            }
            if (fh.FrameSizeOverrideFlag && !fh.ErrorResilientMode) ReadFrameSizeWithRefs(ref br, sh, st, fh);
            else
            {
                ReadFrameSize(ref br, sh, fh);
                ReadRenderSize(ref br, fh);
            }
            fh.AllowHighPrecisionMv = !fh.ForceIntegerMv && br.ReadFlag();
            bool switchable = br.ReadFlag();
            fh.InterpolationFilter = switchable ? 4 : (int)br.ReadBits(2);
            fh.IsMotionModeSwitchable = br.ReadFlag();
            if (fh.ErrorResilientMode || !sh.EnableRefFrameMvs) fh.UseRefFrameMvs = false;
            else fh.UseRefFrameMvs = br.ReadFlag();
            for (int i = 0; i < Av1FrameHeader.RefsPerFrame; i++)
            {
                int refFrame = Av1FrameHeader.LastFrame + i;
                int hint = refOrderHint[fh.RefFrameIdx[i]];
                fh.OrderHints[refFrame] = hint;
                fh.RefFrameSignBias[refFrame] = sh.EnableOrderHint && RelativeDist(sh, hint, fh.OrderHint) > 0 ? 1 : 0;
            }
        }

        if (sh.ReducedStillPictureHeader || fh.DisableCdfUpdate) fh.DisableFrameEndUpdateCdf = true;
        else fh.DisableFrameEndUpdateCdf = br.ReadFlag();

        // load_previous / setup_past_independence: the parameters a frame inherits.
        int[,] prevGm;
        if (fh.PrimaryRefFrame == Av1FrameHeader.PrimaryRefNone)
        {
            prevGm = Av1RefSlot.DefaultGmParams();
            fh.LoopFilterRefDeltas = DefaultRefDeltas();
            fh.LoopFilterModeDeltas = new int[2];
            fh.LoopFilterDeltaEnabled = true;
        }
        else
        {
            var prev = st.Slots[fh.RefFrameIdx[fh.PrimaryRefFrame]];
            prevGm = (int[,])prev.SavedGmParams.Clone();
            fh.LoopFilterRefDeltas = (int[])prev.LoopFilterRefDeltas.Clone();
            fh.LoopFilterModeDeltas = (int[])prev.LoopFilterModeDeltas.Clone();
            fh.FeatureEnabled = (bool[,])prev.FeatureEnabled.Clone();
            fh.FeatureData = (int[,])prev.FeatureData.Clone();
        }

        ReadTileInfo(ref br, sh, fh);
        ReadQuantizationParams(ref br, sh, fh);
        ReadSegmentationParams(ref br, fh);
        fh.DeltaQRes = 0; fh.DeltaQPresent = false;
        if (fh.BaseQIdx > 0) fh.DeltaQPresent = br.ReadFlag();
        if (fh.DeltaQPresent) fh.DeltaQRes = (int)br.ReadBits(2);
        fh.DeltaLfPresent = false; fh.DeltaLfRes = 0; fh.DeltaLfMulti = false;
        if (fh.DeltaQPresent)
        {
            if (!fh.AllowIntrabc) fh.DeltaLfPresent = br.ReadFlag();
            if (fh.DeltaLfPresent)
            {
                fh.DeltaLfRes = (int)br.ReadBits(2);
                fh.DeltaLfMulti = br.ReadFlag();
            }
        }

        fh.CodedLossless = true;
        for (int seg = 0; seg < Av1FrameHeader.MaxSegments; seg++)
        {
            int qindex = GetQIndex(fh, true, seg, 0);
            bool lossless = qindex == 0 && fh.DeltaQYDc == 0 && fh.DeltaQUAc == 0 && fh.DeltaQUDc == 0 && fh.DeltaQVAc == 0 && fh.DeltaQVDc == 0;
            fh.LosslessArray[seg] = lossless;
            if (!lossless) fh.CodedLossless = false;
            if (fh.UsingQmatrix)
            {
                fh.SegQmLevel[0, seg] = lossless ? 15 : fh.QmY;
                fh.SegQmLevel[1, seg] = lossless ? 15 : fh.QmU;
                fh.SegQmLevel[2, seg] = lossless ? 15 : fh.QmV;
            }
        }
        fh.AllLossless = fh.CodedLossless && fh.FrameWidth == fh.UpscaledWidth;

        ReadLoopFilterParams(ref br, sh, fh);
        ReadCdefParams(ref br, sh, fh);
        ReadLrParams(ref br, sh, fh);
        if (fh.CodedLossless) fh.TxMode = 0;
        else fh.TxMode = br.ReadFlag() ? 2 : 1;
        fh.ReferenceSelect = !fh.FrameIsIntra && br.ReadFlag();
        ReadSkipModeParams(ref br, sh, fh, refOrderHint);
        if (fh.FrameIsIntra || fh.ErrorResilientMode || !sh.EnableWarpedMotion) fh.AllowWarpedMotion = false;
        else fh.AllowWarpedMotion = br.ReadFlag();
        fh.ReducedTxSet = br.ReadFlag();
        ReadGlobalMotionParams(ref br, fh, prevGm);
        ReadFilmGrainParams(ref br, sh, st, fh);
        return fh;
    }

    /// <summary>get_relative_dist.</summary>
    public static int RelativeDist(Av1SequenceHeader sh, int a, int b)
    {
        if (!sh.EnableOrderHint) return 0;
        int diff = a - b;
        int m = 1 << (sh.OrderHintBits - 1);
        return (diff & (m - 1)) - (diff & m);
    }

    /// <summary>get_qindex(ignoreDeltaQ, segmentId) with CurrentQIndex.</summary>
    public static int GetQIndex(Av1FrameHeader fh, bool ignoreDeltaQ, int segmentId, int currentQIndex)
    {
        if (fh.SegmentationEnabled && fh.FeatureEnabled[segmentId, 0])
        {
            int data = fh.FeatureData[segmentId, 0];
            int q = fh.BaseQIdx + data;
            if (!ignoreDeltaQ && fh.DeltaQPresent) q = currentQIndex + data;
            return Math.Clamp(q, 0, 255);
        }
        if (!ignoreDeltaQ && fh.DeltaQPresent) return currentQIndex;
        return fh.BaseQIdx;
    }

    // ------------------------------------------------------------------
    // Frame size
    // ------------------------------------------------------------------

    private static void ReadFrameSize(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        if (fh.FrameSizeOverrideFlag)
        {
            fh.FrameWidth = (int)br.ReadBits(sh.FrameWidthBitsMinus1 + 1) + 1;
            fh.FrameHeight = (int)br.ReadBits(sh.FrameHeightBitsMinus1 + 1) + 1;
        }
        else
        {
            fh.FrameWidth = sh.MaxFrameWidth;
            fh.FrameHeight = sh.MaxFrameHeight;
        }
        ReadSuperresParams(ref br, sh, fh);
        ComputeImageSize(fh);
    }

    private static void ReadSuperresParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        fh.UseSuperres = sh.EnableSuperres && br.ReadFlag();
        fh.SuperresDenom = fh.UseSuperres ? (int)br.ReadBits(3) + 9 : 8;
        fh.UpscaledWidth = fh.FrameWidth;
        fh.FrameWidth = (fh.UpscaledWidth * 8 + fh.SuperresDenom / 2) / fh.SuperresDenom;
    }

    private static void ComputeImageSize(Av1FrameHeader fh)
    {
        fh.MiCols = 2 * ((fh.FrameWidth + 7) >> 3);
        fh.MiRows = 2 * ((fh.FrameHeight + 7) >> 3);
    }

    private static void ReadRenderSize(ref Av1BitReader br, Av1FrameHeader fh)
    {
        if (br.ReadFlag())
        {
            fh.RenderWidth = (int)br.ReadBits(16) + 1;
            fh.RenderHeight = (int)br.ReadBits(16) + 1;
        }
        else
        {
            fh.RenderWidth = fh.UpscaledWidth;
            fh.RenderHeight = fh.FrameHeight;
        }
    }

    private static void ReadFrameSizeWithRefs(ref Av1BitReader br, Av1SequenceHeader sh, Av1ReferenceState st, Av1FrameHeader fh)
    {
        for (int i = 0; i < Av1FrameHeader.RefsPerFrame; i++)
        {
            if (br.ReadFlag())
            {
                var r = st.Slots[fh.RefFrameIdx[i]];
                fh.UpscaledWidth = r.UpscaledWidth;
                fh.FrameWidth = fh.UpscaledWidth;
                fh.FrameHeight = r.FrameHeight;
                fh.RenderWidth = r.RenderWidth;
                fh.RenderHeight = r.RenderHeight;
                ReadSuperresParams(ref br, sh, fh);
                ComputeImageSize(fh);
                return;
            }
        }
        ReadFrameSize(ref br, sh, fh);
        ReadRenderSize(ref br, fh);
    }

    // ------------------------------------------------------------------
    // set_frame_refs (spec 7.8)
    // ------------------------------------------------------------------

    private static void SetFrameRefs(Av1FrameHeader fh, Av1SequenceHeader sh, int[] refOrderHint, int lastIdx, int goldIdx)
    {
        var idx = fh.RefFrameIdx;
        for (int i = 0; i < idx.Length; i++) idx[i] = -1;
        idx[0] = lastIdx;
        idx[Av1FrameHeader.GoldenFrame - Av1FrameHeader.LastFrame] = goldIdx;
        var used = new bool[Av1FrameHeader.NumRefFrames];
        used[lastIdx] = true;
        used[goldIdx] = true;
        int curFrameHint = 1 << (sh.OrderHintBits - 1);
        var shifted = new int[Av1FrameHeader.NumRefFrames];
        for (int i = 0; i < shifted.Length; i++) shifted[i] = curFrameHint + RelativeDist(sh, refOrderHint[i], fh.OrderHint);

        int r = FindLatestBackward(shifted, used, curFrameHint);
        if (r >= 0) { idx[Av1FrameHeader.AltrefFrame - 1] = r; used[r] = true; }
        r = FindEarliestBackward(shifted, used, curFrameHint);
        if (r >= 0) { idx[Av1FrameHeader.BwdrefFrame - 1] = r; used[r] = true; }
        r = FindEarliestBackward(shifted, used, curFrameHint);
        if (r >= 0) { idx[Av1FrameHeader.Altref2Frame - 1] = r; used[r] = true; }
        int[] refFrameList = { Av1FrameHeader.Last2Frame, Av1FrameHeader.Last3Frame, Av1FrameHeader.BwdrefFrame, Av1FrameHeader.Altref2Frame, Av1FrameHeader.AltrefFrame };
        foreach (int refFrame in refFrameList)
        {
            if (idx[refFrame - 1] < 0)
            {
                r = FindLatestForward(shifted, used, curFrameHint);
                if (r >= 0) { idx[refFrame - 1] = r; used[r] = true; }
            }
        }
        int earliest = -1, earliestHint = 0;
        for (int i = 0; i < shifted.Length; i++)
            if (earliest < 0 || shifted[i] < earliestHint) { earliest = i; earliestHint = shifted[i]; }
        for (int i = 0; i < idx.Length; i++) if (idx[i] < 0) idx[i] = earliest;
    }

    private static int FindLatestBackward(int[] shifted, bool[] used, int cur)
    {
        int r = -1, latest = 0;
        for (int i = 0; i < shifted.Length; i++)
            if (!used[i] && shifted[i] >= cur && (r < 0 || shifted[i] >= latest)) { r = i; latest = shifted[i]; }
        return r;
    }

    private static int FindEarliestBackward(int[] shifted, bool[] used, int cur)
    {
        int r = -1, earliest = 0;
        for (int i = 0; i < shifted.Length; i++)
            if (!used[i] && shifted[i] >= cur && (r < 0 || shifted[i] < earliest)) { r = i; earliest = shifted[i]; }
        return r;
    }

    private static int FindLatestForward(int[] shifted, bool[] used, int cur)
    {
        int r = -1, latest = 0;
        for (int i = 0; i < shifted.Length; i++)
            if (!used[i] && shifted[i] < cur && (r < 0 || shifted[i] >= latest)) { r = i; latest = shifted[i]; }
        return r;
    }

    // ------------------------------------------------------------------
    // Tile info (5.9.15)
    // ------------------------------------------------------------------

    private static int TileLog2(int blk, int target)
    {
        int k = 0;
        while ((blk << k) < target) k++;
        return k;
    }

    private static int ReadNs(ref Av1BitReader br, int n)
    {
        int w = 0;
        for (int x = n; x != 0; x >>= 1) w++;
        int m = (1 << w) - n;
        int v = (int)br.ReadBits(w - 1);
        if (v < m) return v;
        int extra = (int)br.ReadBits(1);
        return (v << 1) - m + extra;
    }

    private static void ReadTileInfo(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        bool sb128 = sh.Use128x128Superblock;
        int sbCols = sb128 ? (fh.MiCols + 31) >> 5 : (fh.MiCols + 15) >> 4;
        int sbRows = sb128 ? (fh.MiRows + 31) >> 5 : (fh.MiRows + 15) >> 4;
        int sbShift = sb128 ? 5 : 4;
        int sbSize = sbShift + 2;
        int maxTileWidthSb = 4096 >> sbSize;
        int maxTileAreaSb = (4096 * 2304) >> (2 * sbSize);
        int minLog2TileCols = TileLog2(maxTileWidthSb, sbCols);
        int maxLog2TileCols = TileLog2(1, Math.Min(sbCols, 64));
        int maxLog2TileRows = TileLog2(1, Math.Min(sbRows, 64));
        int minLog2Tiles = Math.Max(minLog2TileCols, TileLog2(maxTileAreaSb, sbRows * sbCols));
        var colStarts = new List<int>();
        var rowStarts = new List<int>();
        bool uniform = br.ReadFlag();
        if (uniform)
        {
            fh.TileColsLog2 = minLog2TileCols;
            while (fh.TileColsLog2 < maxLog2TileCols)
            {
                if (br.ReadFlag()) fh.TileColsLog2++;
                else break;
            }
            int tileWidthSb = (sbCols + (1 << fh.TileColsLog2) - 1) >> fh.TileColsLog2;
            for (int startSb = 0; startSb < sbCols; startSb += tileWidthSb) colStarts.Add(startSb << sbShift);
            int minLog2TileRows = Math.Max(minLog2Tiles - fh.TileColsLog2, 0);
            fh.TileRowsLog2 = minLog2TileRows;
            while (fh.TileRowsLog2 < maxLog2TileRows)
            {
                if (br.ReadFlag()) fh.TileRowsLog2++;
                else break;
            }
            int tileHeightSb = (sbRows + (1 << fh.TileRowsLog2) - 1) >> fh.TileRowsLog2;
            for (int startSb = 0; startSb < sbRows; startSb += tileHeightSb) rowStarts.Add(startSb << sbShift);
        }
        else
        {
            int widestTileSb = 0;
            for (int startSb = 0; startSb < sbCols;)
            {
                colStarts.Add(startSb << sbShift);
                int maxWidth = Math.Min(sbCols - startSb, maxTileWidthSb);
                int sizeSb = ReadNs(ref br, maxWidth) + 1;
                widestTileSb = Math.Max(sizeSb, widestTileSb);
                startSb += sizeSb;
            }
            fh.TileColsLog2 = TileLog2(1, colStarts.Count);
            int area = minLog2Tiles > 0 ? (sbRows * sbCols) >> (minLog2Tiles + 1) : sbRows * sbCols;
            int maxTileHeightSb = Math.Max(area / widestTileSb, 1);
            for (int startSb = 0; startSb < sbRows;)
            {
                rowStarts.Add(startSb << sbShift);
                int maxHeight = Math.Min(sbRows - startSb, maxTileHeightSb);
                int sizeSb = ReadNs(ref br, maxHeight) + 1;
                startSb += sizeSb;
            }
            fh.TileRowsLog2 = TileLog2(1, rowStarts.Count);
        }
        fh.TileCols = colStarts.Count;
        fh.TileRows = rowStarts.Count;
        colStarts.Add(fh.MiCols);
        rowStarts.Add(fh.MiRows);
        fh.MiColStarts = colStarts.ToArray();
        fh.MiRowStarts = rowStarts.ToArray();
        if (fh.TileColsLog2 > 0 || fh.TileRowsLog2 > 0)
        {
            fh.ContextUpdateTileId = (int)br.ReadBits(fh.TileRowsLog2 + fh.TileColsLog2);
            fh.TileSizeBytes = (int)br.ReadBits(2) + 1;
        }
        else
        {
            fh.ContextUpdateTileId = 0;
            fh.TileSizeBytes = 4;
        }
    }

    // ------------------------------------------------------------------
    // Quantization, segmentation
    // ------------------------------------------------------------------

    private static int ReadSu(ref Av1BitReader br, int n)
    {
        int v = (int)br.ReadBits(n);
        int signMask = 1 << (n - 1);
        if ((v & signMask) != 0) v -= 2 * signMask;
        return v;
    }

    private static int ReadDeltaQ(ref Av1BitReader br) => br.ReadFlag() ? ReadSu(ref br, 7) : 0;

    private static void ReadQuantizationParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        fh.BaseQIdx = (int)br.ReadBits(8);
        fh.DeltaQYDc = ReadDeltaQ(ref br);
        if (sh.NumPlanes > 1)
        {
            bool diffUvDelta = sh.SeparateUvDeltas && br.ReadFlag();
            fh.DeltaQUDc = ReadDeltaQ(ref br);
            fh.DeltaQUAc = ReadDeltaQ(ref br);
            if (diffUvDelta)
            {
                fh.DeltaQVDc = ReadDeltaQ(ref br);
                fh.DeltaQVAc = ReadDeltaQ(ref br);
            }
            else
            {
                fh.DeltaQVDc = fh.DeltaQUDc;
                fh.DeltaQVAc = fh.DeltaQUAc;
            }
        }
        fh.UsingQmatrix = br.ReadFlag();
        if (fh.UsingQmatrix)
        {
            fh.QmY = (int)br.ReadBits(4);
            fh.QmU = (int)br.ReadBits(4);
            fh.QmV = !sh.SeparateUvDeltas ? fh.QmU : (int)br.ReadBits(4);
        }
    }

    private static void ReadSegmentationParams(ref Av1BitReader br, Av1FrameHeader fh)
    {
        fh.SegmentationEnabled = br.ReadFlag();
        if (fh.SegmentationEnabled)
        {
            if (fh.PrimaryRefFrame == Av1FrameHeader.PrimaryRefNone)
            {
                fh.SegmentationUpdateMap = true;
                fh.SegmentationTemporalUpdate = false;
                fh.SegmentationUpdateData = true;
            }
            else
            {
                fh.SegmentationUpdateMap = br.ReadFlag();
                fh.SegmentationTemporalUpdate = fh.SegmentationUpdateMap && br.ReadFlag();
                fh.SegmentationUpdateData = br.ReadFlag();
            }
            if (fh.SegmentationUpdateData)
            {
                for (int i = 0; i < Av1FrameHeader.MaxSegments; i++)
                {
                    for (int j = 0; j < Av1FrameHeader.SegLvlMax; j++)
                    {
                        bool enabled = br.ReadFlag();
                        fh.FeatureEnabled[i, j] = enabled;
                        int clipped = 0;
                        if (enabled)
                        {
                            int bits = FeatureBits[j];
                            int limit = FeatureMax[j];
                            if (FeatureSigned[j]) clipped = Math.Clamp(ReadSu(ref br, 1 + bits), -limit, limit);
                            else clipped = Math.Clamp((int)br.ReadBits(bits), 0, limit);
                        }
                        fh.FeatureData[i, j] = clipped;
                    }
                }
            }
        }
        else
        {
            fh.FeatureEnabled = new bool[Av1FrameHeader.MaxSegments, Av1FrameHeader.SegLvlMax];
            fh.FeatureData = new int[Av1FrameHeader.MaxSegments, Av1FrameHeader.SegLvlMax];
        }
        fh.SegIdPreSkip = false;
        fh.LastActiveSegId = 0;
        for (int i = 0; i < Av1FrameHeader.MaxSegments; i++)
            for (int j = 0; j < Av1FrameHeader.SegLvlMax; j++)
                if (fh.FeatureEnabled[i, j])
                {
                    fh.LastActiveSegId = i;
                    if (j >= 5) fh.SegIdPreSkip = true;
                }
    }

    // ------------------------------------------------------------------
    // Loop filter, CDEF, loop restoration
    // ------------------------------------------------------------------

    private static void ReadLoopFilterParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        if (fh.CodedLossless || fh.AllowIntrabc)
        {
            fh.LoopFilterLevel[0] = 0;
            fh.LoopFilterLevel[1] = 0;
            fh.LoopFilterRefDeltas = DefaultRefDeltas();
            fh.LoopFilterModeDeltas = new int[2];
            return;
        }
        fh.LoopFilterLevel[0] = (int)br.ReadBits(6);
        fh.LoopFilterLevel[1] = (int)br.ReadBits(6);
        if (sh.NumPlanes > 1 && (fh.LoopFilterLevel[0] != 0 || fh.LoopFilterLevel[1] != 0))
        {
            fh.LoopFilterLevel[2] = (int)br.ReadBits(6);
            fh.LoopFilterLevel[3] = (int)br.ReadBits(6);
        }
        fh.LoopFilterSharpness = (int)br.ReadBits(3);
        fh.LoopFilterDeltaEnabled = br.ReadFlag();
        if (fh.LoopFilterDeltaEnabled)
        {
            fh.LoopFilterDeltaUpdate = br.ReadFlag();
            if (fh.LoopFilterDeltaUpdate)
            {
                for (int i = 0; i < Av1FrameHeader.NumRefFrames; i++)
                    if (br.ReadFlag()) fh.LoopFilterRefDeltas[i] = ReadSu(ref br, 7);
                for (int i = 0; i < 2; i++)
                    if (br.ReadFlag()) fh.LoopFilterModeDeltas[i] = ReadSu(ref br, 7);
            }
        }
    }

    private static void ReadCdefParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        if (fh.CodedLossless || fh.AllowIntrabc || !sh.EnableCdef)
        {
            fh.CdefBits = 0;
            fh.CdefYPriStrength[0] = fh.CdefYSecStrength[0] = fh.CdefUvPriStrength[0] = fh.CdefUvSecStrength[0] = 0;
            fh.CdefDamping = 3;
            return;
        }
        fh.CdefDamping = (int)br.ReadBits(2) + 3;
        fh.CdefBits = (int)br.ReadBits(2);
        for (int i = 0; i < (1 << fh.CdefBits); i++)
        {
            fh.CdefYPriStrength[i] = (int)br.ReadBits(4);
            fh.CdefYSecStrength[i] = (int)br.ReadBits(2);
            if (fh.CdefYSecStrength[i] == 3) fh.CdefYSecStrength[i]++;
            if (sh.NumPlanes > 1)
            {
                fh.CdefUvPriStrength[i] = (int)br.ReadBits(4);
                fh.CdefUvSecStrength[i] = (int)br.ReadBits(2);
                if (fh.CdefUvSecStrength[i] == 3) fh.CdefUvSecStrength[i]++;
            }
        }
    }

    private static void ReadLrParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        fh.UsesLr = false;
        if (fh.AllLossless || fh.AllowIntrabc || !sh.EnableRestoration) return;
        bool usesChromaLr = false;
        for (int i = 0; i < sh.NumPlanes; i++)
        {
            int t = RemapLrType[(int)br.ReadBits(2)];
            fh.FrameRestorationType[i] = t;
            if (t != 0)
            {
                fh.UsesLr = true;
                if (i > 0) usesChromaLr = true;
            }
        }
        if (!fh.UsesLr) return;
        int shift;
        if (sh.Use128x128Superblock) shift = (int)br.ReadBits(1) + 1;
        else
        {
            shift = (int)br.ReadBits(1);
            if (shift != 0) shift += (int)br.ReadBits(1);
        }
        fh.LoopRestorationSize[0] = 256 >> (2 - shift);
        int uvShift = sh.SubsamplingX != 0 && sh.SubsamplingY != 0 && usesChromaLr ? (int)br.ReadBits(1) : 0;
        fh.LoopRestorationSize[1] = fh.LoopRestorationSize[0] >> uvShift;
        fh.LoopRestorationSize[2] = fh.LoopRestorationSize[0] >> uvShift;
    }

    // ------------------------------------------------------------------
    // Skip mode (5.9.22)
    // ------------------------------------------------------------------

    private static void ReadSkipModeParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1FrameHeader fh, int[] refOrderHint)
    {
        bool allowed = false;
        if (!fh.FrameIsIntra && fh.ReferenceSelect && sh.EnableOrderHint)
        {
            int forwardIdx = -1, backwardIdx = -1, forwardHint = 0, backwardHint = 0;
            for (int i = 0; i < Av1FrameHeader.RefsPerFrame; i++)
            {
                int refHint = refOrderHint[fh.RefFrameIdx[i]];
                if (RelativeDist(sh, refHint, fh.OrderHint) < 0)
                {
                    if (forwardIdx < 0 || RelativeDist(sh, refHint, forwardHint) > 0) { forwardIdx = i; forwardHint = refHint; }
                }
                else if (RelativeDist(sh, refHint, fh.OrderHint) > 0)
                {
                    if (backwardIdx < 0 || RelativeDist(sh, refHint, backwardHint) < 0) { backwardIdx = i; backwardHint = refHint; }
                }
            }
            if (forwardIdx < 0) allowed = false;
            else if (backwardIdx >= 0)
            {
                allowed = true;
                fh.SkipModeFrame[0] = Av1FrameHeader.LastFrame + Math.Min(forwardIdx, backwardIdx);
                fh.SkipModeFrame[1] = Av1FrameHeader.LastFrame + Math.Max(forwardIdx, backwardIdx);
            }
            else
            {
                int secondIdx = -1, secondHint = 0;
                for (int i = 0; i < Av1FrameHeader.RefsPerFrame; i++)
                {
                    int refHint = refOrderHint[fh.RefFrameIdx[i]];
                    if (RelativeDist(sh, refHint, forwardHint) < 0)
                        if (secondIdx < 0 || RelativeDist(sh, refHint, secondHint) > 0) { secondIdx = i; secondHint = refHint; }
                }
                if (secondIdx >= 0)
                {
                    allowed = true;
                    fh.SkipModeFrame[0] = Av1FrameHeader.LastFrame + Math.Min(forwardIdx, secondIdx);
                    fh.SkipModeFrame[1] = Av1FrameHeader.LastFrame + Math.Max(forwardIdx, secondIdx);
                }
            }
        }
        fh.SkipModePresent = allowed && br.ReadFlag();
    }

    // ------------------------------------------------------------------
    // Global motion (5.9.24, 5.9.25, 5.9.26 - 5.9.28)
    // ------------------------------------------------------------------

    private static void ReadGlobalMotionParams(ref Av1BitReader br, Av1FrameHeader fh, int[,] prevGm)
    {
        fh.GmParams = Av1RefSlot.DefaultGmParams();
        for (int r = 0; r < Av1FrameHeader.NumRefFrames; r++) fh.GmType[r] = Av1FrameHeader.Identity;
        if (fh.FrameIsIntra) return;
        for (int r = Av1FrameHeader.LastFrame; r <= Av1FrameHeader.AltrefFrame; r++)
        {
            int type = Av1FrameHeader.Identity;
            if (br.ReadFlag())
            {
                if (br.ReadFlag()) type = Av1FrameHeader.Rotzoom;
                else type = br.ReadFlag() ? Av1FrameHeader.Translation : Av1FrameHeader.Affine;
            }
            fh.GmType[r] = type;
            if (type >= Av1FrameHeader.Rotzoom)
            {
                ReadGlobalParam(ref br, fh, prevGm, type, r, 2);
                ReadGlobalParam(ref br, fh, prevGm, type, r, 3);
                if (type == Av1FrameHeader.Affine)
                {
                    ReadGlobalParam(ref br, fh, prevGm, type, r, 4);
                    ReadGlobalParam(ref br, fh, prevGm, type, r, 5);
                }
                else
                {
                    fh.GmParams[r, 4] = -fh.GmParams[r, 3];
                    fh.GmParams[r, 5] = fh.GmParams[r, 2];
                }
            }
            if (type >= Av1FrameHeader.Translation)
            {
                ReadGlobalParam(ref br, fh, prevGm, type, r, 0);
                ReadGlobalParam(ref br, fh, prevGm, type, r, 1);
            }
        }
    }

    private static void ReadGlobalParam(ref Av1BitReader br, Av1FrameHeader fh, int[,] prevGm, int type, int r, int idx)
    {
        int absBits = 12, precBits = 15;   // GM_ABS_ALPHA_BITS, GM_ALPHA_PREC_BITS
        if (idx < 2)
        {
            if (type == Av1FrameHeader.Translation)
            {
                int hp = fh.AllowHighPrecisionMv ? 0 : 1;
                absBits = 9 - hp;          // GM_ABS_TRANS_ONLY_BITS
                precBits = 3 - hp;         // GM_TRANS_ONLY_PREC_BITS
            }
            else
            {
                absBits = 12;              // GM_ABS_TRANS_BITS
                precBits = 6;              // GM_TRANS_PREC_BITS
            }
        }
        int precDiff = Av1FrameHeader.WarpedModelPrecBits - precBits;
        int round = idx % 3 == 2 ? 1 << Av1FrameHeader.WarpedModelPrecBits : 0;
        int sub = idx % 3 == 2 ? 1 << precBits : 0;
        int mx = 1 << absBits;
        int rr = (prevGm[r, idx] >> precDiff) - sub;
        fh.GmParams[r, idx] = (DecodeSignedSubexpWithRef(ref br, -mx, mx + 1, rr) << precDiff) + round;
    }

    private static int DecodeSignedSubexpWithRef(ref Av1BitReader br, int low, int high, int r)
        => DecodeUnsignedSubexpWithRef(ref br, high - low, r - low) + low;

    private static int DecodeUnsignedSubexpWithRef(ref Av1BitReader br, int mx, int r)
    {
        int v = DecodeSubexp(ref br, mx);
        if ((r << 1) <= mx) return InverseRecenter(r, v);
        return mx - 1 - InverseRecenter(mx - 1 - r, v);
    }

    private static int DecodeSubexp(ref Av1BitReader br, int numSyms)
    {
        int i = 0, mk = 0, k = 3;
        while (true)
        {
            int b2 = i != 0 ? k + i - 1 : k;
            int a = 1 << b2;
            if (numSyms <= mk + 3 * a) return ReadNs(ref br, numSyms - mk) + mk;
            if (br.ReadFlag())
            {
                i++;
                mk += a;
            }
            else
            {
                return (int)br.ReadBits(b2) + mk;
            }
        }
    }

    private static int InverseRecenter(int r, int v)
    {
        if (v > 2 * r) return v;
        if ((v & 1) != 0) return r - ((v + 1) >> 1);
        return r + (v >> 1);
    }

    // ------------------------------------------------------------------
    // Film grain (5.9.30)
    // ------------------------------------------------------------------

    private static void ReadFilmGrainParams(ref Av1BitReader br, Av1SequenceHeader sh, Av1ReferenceState st, Av1FrameHeader fh)
    {
        var g = new Av1FilmGrainParams();
        fh.FilmGrain = g;
        if (!sh.FilmGrainParamsPresent || (!fh.ShowFrame && !fh.ShowableFrame)) return;
        g.ApplyGrain = br.ReadFlag();
        if (!g.ApplyGrain) return;
        g.GrainSeed = (int)br.ReadBits(16);
        g.UpdateGrain = fh.FrameType != Av1FrameType.Inter || br.ReadFlag();
        if (!g.UpdateGrain)
        {
            int refIdx = (int)br.ReadBits(3);
            int seed = g.GrainSeed;
            g = st.Slots[refIdx].FilmGrain.Clone();
            g.GrainSeed = seed;
            fh.FilmGrain = g;
            return;
        }
        g.NumYPoints = (int)br.ReadBits(4);
        for (int i = 0; i < g.NumYPoints; i++)
        {
            g.PointYValue[i] = (int)br.ReadBits(8);
            g.PointYScaling[i] = (int)br.ReadBits(8);
        }
        g.ChromaScalingFromLuma = !sh.Monochrome && br.ReadFlag();
        if (sh.Monochrome || g.ChromaScalingFromLuma || (sh.SubsamplingX == 1 && sh.SubsamplingY == 1 && g.NumYPoints == 0))
        {
            g.NumCbPoints = 0;
            g.NumCrPoints = 0;
        }
        else
        {
            g.NumCbPoints = (int)br.ReadBits(4);
            for (int i = 0; i < g.NumCbPoints; i++)
            {
                g.PointCbValue[i] = (int)br.ReadBits(8);
                g.PointCbScaling[i] = (int)br.ReadBits(8);
            }
            g.NumCrPoints = (int)br.ReadBits(4);
            for (int i = 0; i < g.NumCrPoints; i++)
            {
                g.PointCrValue[i] = (int)br.ReadBits(8);
                g.PointCrScaling[i] = (int)br.ReadBits(8);
            }
        }
        g.GrainScalingMinus8 = (int)br.ReadBits(2);
        g.ArCoeffLag = (int)br.ReadBits(2);
        int numPosLuma = 2 * g.ArCoeffLag * (g.ArCoeffLag + 1);
        int numPosChroma = numPosLuma;
        if (g.NumYPoints != 0)
        {
            numPosChroma = numPosLuma + 1;
            for (int i = 0; i < numPosLuma; i++) g.ArCoeffsYPlus128[i] = (int)br.ReadBits(8);
        }
        if (g.ChromaScalingFromLuma || g.NumCbPoints != 0)
            for (int i = 0; i < numPosChroma; i++) g.ArCoeffsCbPlus128[i] = (int)br.ReadBits(8);
        if (g.ChromaScalingFromLuma || g.NumCrPoints != 0)
            for (int i = 0; i < numPosChroma; i++) g.ArCoeffsCrPlus128[i] = (int)br.ReadBits(8);
        g.ArCoeffShiftMinus6 = (int)br.ReadBits(2);
        g.GrainScaleShift = (int)br.ReadBits(2);
        if (g.NumCbPoints != 0)
        {
            g.CbMult = (int)br.ReadBits(8);
            g.CbLumaMult = (int)br.ReadBits(8);
            g.CbOffset = (int)br.ReadBits(9);
        }
        if (g.NumCrPoints != 0)
        {
            g.CrMult = (int)br.ReadBits(8);
            g.CrLumaMult = (int)br.ReadBits(8);
            g.CrOffset = (int)br.ReadBits(9);
        }
        g.OverlapFlag = br.ReadFlag();
        g.ClipToRestrictedRange = br.ReadFlag();
    }

    // ------------------------------------------------------------------
    // Reference frame update (7.20)
    // ------------------------------------------------------------------

    /// <summary>
    /// The reference update process after a frame (or a shown existing key frame) is decoded: every slot in
    /// refresh_frame_flags now holds this frame's facts.
    /// </summary>
    public static void UpdateReferences(Av1ReferenceState st, Av1SequenceHeader sh, Av1FrameHeader fh)
    {
        if (fh.ShowExistingFrame && fh.FrameType != Av1FrameType.Key) return;
        if (fh.ShowExistingFrame)
        {
            // A shown key frame is loaded and becomes a key frame for every slot (7.21 load_reference_frame + 7.20).
            var src = st.Slots[fh.FrameToShowMapIdx];
            for (int i = 0; i < Av1FrameHeader.NumRefFrames; i++)
                if (i != fh.FrameToShowMapIdx) st.Slots[i] = CloneSlot(src);
            return;
        }
        for (int i = 0; i < Av1FrameHeader.NumRefFrames; i++)
        {
            if (((fh.RefreshFrameFlags >> i) & 1) == 0) continue;
            var s = new Av1RefSlot
            {
                Valid = true,
                FrameId = fh.CurrentFrameId,
                FrameType = fh.FrameType,
                OrderHint = fh.OrderHint,
                UpscaledWidth = fh.UpscaledWidth,
                FrameWidth = fh.FrameWidth,
                FrameHeight = fh.FrameHeight,
                RenderWidth = fh.RenderWidth,
                RenderHeight = fh.RenderHeight,
                MiCols = fh.MiCols,
                MiRows = fh.MiRows,
                BitDepth = sh.BitDepth,
                SubsamplingX = sh.SubsamplingX,
                SubsamplingY = sh.SubsamplingY,
                Showable = fh.ShowableFrame,
                SavedOrderHints = (int[])fh.OrderHints.Clone(),
                SavedGmParams = (int[,])fh.GmParams.Clone(),
                LoopFilterRefDeltas = (int[])fh.LoopFilterRefDeltas.Clone(),
                LoopFilterModeDeltas = (int[])fh.LoopFilterModeDeltas.Clone(),
                FeatureEnabled = (bool[,])fh.FeatureEnabled.Clone(),
                FeatureData = (int[,])fh.FeatureData.Clone(),
                FilmGrain = fh.FilmGrain.Clone(),
            };
            st.Slots[i] = s;
        }
        st.CurrentFrameId = fh.CurrentFrameId;
        st.OrderHints = (int[])fh.OrderHints.Clone();
    }

    private static Av1RefSlot CloneSlot(Av1RefSlot s) => new()
    {
        Valid = s.Valid, FrameId = s.FrameId, FrameType = s.FrameType, OrderHint = s.OrderHint,
        UpscaledWidth = s.UpscaledWidth, FrameWidth = s.FrameWidth, FrameHeight = s.FrameHeight,
        RenderWidth = s.RenderWidth, RenderHeight = s.RenderHeight, MiCols = s.MiCols, MiRows = s.MiRows,
        BitDepth = s.BitDepth, SubsamplingX = s.SubsamplingX, SubsamplingY = s.SubsamplingY, Showable = s.Showable,
        SavedOrderHints = (int[])s.SavedOrderHints.Clone(), SavedGmParams = (int[,])s.SavedGmParams.Clone(),
        LoopFilterRefDeltas = (int[])s.LoopFilterRefDeltas.Clone(), LoopFilterModeDeltas = (int[])s.LoopFilterModeDeltas.Clone(),
        FeatureEnabled = (bool[,])s.FeatureEnabled.Clone(), FeatureData = (int[,])s.FeatureData.Clone(),
        FilmGrain = s.FilmGrain.Clone(),
    };
}

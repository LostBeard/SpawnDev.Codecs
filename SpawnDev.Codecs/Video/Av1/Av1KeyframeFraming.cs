// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 keyframe framing: the Temporal Delimiter + Sequence Header OBUs and the uncompressed frame header for a
// (width, height, q) keyframe. Shared by the GPU encoder (Av1KeyframeEncoderGpu uploads BuildFramingBlob's bytes) and
// the CPU reference encoder in SpawnDev.Codecs.References. Same settings as the encoder's v1 bitstream: profile 0,
// 8-bit 4:2:0, 64x64 superblocks, uniform tile spacing (the grid is an Av1TileLayout), loop filter / CDEF / LR /
// segmentation off.
//
// The level. The sequence header signals the level and tier the stream conforms to (Av1Level, AV1 spec Annex A.3).
// Picture size, frame rate and tile grid decide which levels are possible at all; among those, the bytes of the coded
// frame decide (frame size limit, bit rate limit), and those are known only after the tiles are coded. So the framing
// holds one sequence header per possible level / tier (BuildLevelCandidates, in order of preference, each with the
// largest Frame OBU it allows) and the frame gets the first one it fits: Av1ObuAssembleKernel picks it on the
// accelerator, the CPU reference with SelectLevelCandidate. The sequence headers differ only in seq_level_idx and
// seq_tier (and by one bit of length: the tier is coded from level 4.0 up).
//
using SpawnDev.Codecs.EntropyCoders;
using Av1FilmGrainParams = SpawnDev.Codecs.Video.Av1.Decoder.Av1FilmGrainParams;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The tools a sequence header enables for its whole stream.</summary>
[Flags]
internal enum Av1SequenceTools
{
    /// <summary>None.</summary>
    None = 0,
    /// <summary>enable_filter_intra: every DC_PRED luma block then says whether one of the five recursive filters predicts it.</summary>
    FilterIntra = 1,
    /// <summary>enable_intra_edge_filter: directional modes smooth, or double, the row above and the column to the left before they predict from them.</summary>
    EdgeFilter = 2,
    /// <summary>enable_restoration: every frame header then says which planes have loop restoration.</summary>
    Restoration = 4,
    /// <summary>seq_force_screen_content_tools: every DC_PRED block then says whether it has a palette. Vectors stay in quarter pixels, and no block is copied from its own frame.</summary>
    Palette = 8,
    /// <summary>enable_order_hint: every frame then says when it is shown (<see cref="Av1OrderHints"/>), which mirrors the vectors predicted from the other direction and allows skip_mode.</summary>
    OrderHints = 16,
    /// <summary>enable_dual_filter: a block that says its interpolation filter says one for each direction.</summary>
    DualFilters = 32,
    /// <summary>enable_jnt_comp: a block of two references says whether it is their mean or weights them by how far away they are. Only with <see cref="OrderHints"/>.</summary>
    DistanceWeights = 64,
    /// <summary>enable_warped_motion: every inter frame whose probabilities adapt then says whether its blocks may be warped.</summary>
    WarpedMotion = 128,
    /// <summary>enable_masked_compound: a block of two references says whether a mask divides it between them.</summary>
    MaskedCompound = 256,
    /// <summary>enable_ref_frame_mvs: every inter frame whose probabilities adapt then says whether its blocks predict vectors from those of earlier frames. Only with <see cref="OrderHints"/>.</summary>
    EarlierVectors = 512,
    /// <summary>separate_uv_delta_q: every frame header then says whether V has a quantizer of its own.</summary>
    SeparateChroma = 1024,
}

/// <summary>When an inter frame is shown, counted in frames from its key frame on, and when those in the eight slots are, for a stream with <see cref="Av1SequenceTools.OrderHints"/>.</summary>
internal readonly record struct Av1OrderHints(int Own, int[] Slots)
{
    /// <summary>OrderHintBits.</summary>
    public const int Bits = 7;
    /// <summary>A frame and its references are less than this apart: a decoder takes a larger distance for one in the other direction.</summary>
    public const int Reach = 1 << (Bits - 1);
    /// <summary>What a header says of a count.</summary>
    public static int Coded(int hint) => hint & ((1 << Bits) - 1);
}

/// <summary>
/// What a stream's sequence header says of its pictures. The default is a video's: 4:2:0 in studio range, colours not named.
/// </summary>
/// <param name="Monochrome">No chroma: neither headers nor blocks have anything for it.</param>
/// <param name="StillPicture">The stream is one picture.</param>
/// <param name="FullRange">Samples from 0 to 255 instead of studio range.</param>
/// <param name="Color">The colour primaries, transfer characteristics and matrix coefficients (ITU-T H.273); null: not named.</param>
/// <param name="ExtraBits">Bits a sample above 8: 0, 2 or 4.</param>
/// <param name="Chroma">4:2:0, 4:2:2 (chroma half as wide as luma, and as high) or 4:4:4 (as large); AV1 has no 4:4:0.</param>
/// <param name="FilmGrain">The frames' headers say what film grain a player is to add to them.</param>
/// <param name="SpatialLayers">More than 1: every picture is there so many times, each time better than before, as layers of one temporal unit; a decoder shows the last it takes.</param>
/// <param name="SuperResolution">9 to 16: only 8 / this of every frame's width is coded, and decoders make it as wide as the picture again (<see cref="Av1SuperResolutionGpu"/>); 0: all of it.</param>
/// <param name="TemporalLayers">More than 1: every frame is of one of so many layers, and refers to none of a higher one: a decoder can leave the higher ones out.</param>
/// <param name="Resizes">The frames can be coded in several sizes, up to that of the pictures: every one with a <paramref name="SuperResolution"/> and an <see cref="Av1InterFrameEncoderGpu.Resize"/> of its own.</param>
internal readonly record struct Av1StreamFormat(bool Monochrome = false, bool StillPicture = false, bool FullRange = false, (int Primaries, int Transfer, int Matrix)? Color = null, int ExtraBits = 0,
    ChromaSampling Chroma = ChromaSampling.Yuv420, int SpatialLayers = 1, bool FilmGrain = false, int TemporalLayers = 1, int SuperResolution = 0, bool Resizes = false)
{
    /// <summary>Bits a sample.</summary>
    public int BitDepth => 8 + ExtraBits;

    /// <summary>seq_profile: 12 bits and 4:2:2 are of the professional one, 4:4:4 with fewer bits of the high one, the rest of the main one.</summary>
    public int Profile => ExtraBits > 2 | Chroma == ChromaSampling.Yuv422 ? 2 : Chroma == ChromaSampling.Yuv444 ? 1 : 0;
}

/// <summary>Where an inter frame finds its references among the eight slots a decoder keeps, and which it takes itself.</summary>
/// <param name="Last">LAST_FRAME's, and that of every name that has none of its own.</param>
/// <param name="Older">GOLDEN_FRAME's: an older frame, or the last.</param>
/// <param name="Ahead">ALTREF_FRAME's: a frame that is shown later, or the last.</param>
/// <param name="Target">The one the frame takes (refresh_frame_flags).</param>
/// <param name="Hidden">It is not shown now: show_existing_frame shows it when it is its turn.</param>
/// <param name="Follows">It is in the temporal unit of the hidden frame before it: no temporal delimiter.</param>
/// <param name="Kept">It takes a slot; false: no frame after it refers to it.</param>
/// <param name="Layer">Its temporal layer, in a stream that has several.</param>
internal readonly record struct Av1FrameSlots(int Last = 0, int Older = 0, int Ahead = 0, int Target = 0, bool Hidden = false, bool Follows = false, bool Kept = true, int Layer = 0);

/// <summary>What a frame between key frames is.</summary>
internal enum Av1BetweenKind
{
    /// <summary>Predicted from its references; it takes one slot.</summary>
    Inter,
    /// <summary>No block is predicted from another frame, as in a key frame, but the sequence goes on (INTRA_ONLY_FRAME). Every later frame is predicted from it or from later ones.</summary>
    IntraOnly,
    /// <summary>An inter frame that takes every slot and needs nothing but its references' pictures (SWITCH_FRAME): a player can come from another encoding of the film to this one here.</summary>
    Switch,
}

/// <summary>What an inter frame's header says of its vectors and references.</summary>
/// <param name="HighPrecision">They have eighths of a pixel (allow_high_precision_mv).</param>
/// <param name="Filter">interpolation_filter: 0 to 2 the one of every block, <see cref="Av1InterEncodeKernels.SwitchableFilter"/>: each says its own.</param>
/// <param name="Slots">The slots of its references and its own.</param>
/// <param name="Pairs">Every block says whether it has one reference or two (reference_select).</param>
/// <param name="AllTypes">The blocks may have any transform type their size allows (reduced_tx_set 0).</param>
/// <param name="Overlaps">Blocks of one reference beside an inter block say whether they overlap it, or with <paramref name="Warps"/> are warped (is_motion_mode_switchable).</param>
/// <param name="SelectTransforms">The blocks say their transforms' sizes (tx_mode_select).</param>
/// <param name="Warps">Blocks may be warped (allow_warped_motion): not with fixed probabilities, whose frames are error resilient.</param>
/// <param name="EarlierVectors">The vectors of earlier frames are among those that a block predicts its own from (use_ref_frame_mvs): not with fixed probabilities either.</param>
/// <param name="Kind">What kind of frame it is.</param>
/// <param name="Resilient">Nothing of another frame but its picture is needed to read it (error_resilient_mode); so it is with fixed probabilities and in a switch frame anyway.</param>
/// <param name="Models">How the picture moves against its references (null: not at all).</param>
/// <param name="ModelsBefore">How that of the frame did whose probabilities it goes on from: what its own are coded against.</param>
/// <param name="SkipModeWith">With <paramref name="SkipModes"/>: the reference that skip_mode means beside LAST_FRAME (SkipModeFrame[1]); a pair with another one is not coded by it.</param>
/// <param name="OwnProbabilities">What it leaves its probabilities as is not kept with it (disable_frame_end_update_cdf): the frames after it can be read before it is.</param>
internal readonly record struct Av1InterSyntax(bool HighPrecision = false, int Filter = 0, Av1FrameSlots Slots = default, bool Pairs = false, bool AllTypes = false, bool Overlaps = false, bool SkipModes = false,
    bool SelectTransforms = false, bool Warps = false, bool EarlierVectors = false, Av1BetweenKind Kind = Av1BetweenKind.Inter, bool Resilient = false, bool OwnProbabilities = false,
    Av1GlobalModels? Models = null, Av1GlobalModels? ModelsBefore = null, int SkipModeWith = 0);

/// <summary>The probabilities a frame is coded with.</summary>
internal enum Av1Probabilities
{
    /// <summary>libaom's defaults from the first symbol to the last (disable_cdf_update).</summary>
    Fixed,
    /// <summary>The defaults, adapted from symbol to symbol; the largest tile's last ones are kept with the frame.</summary>
    Adapted,
    /// <summary>The ones kept with the frame's reference (primary_ref_frame), adapted from there. Inter frames only.</summary>
    Continued,
}

/// <summary>AV1 keyframe framing bytes (TD + SH OBUs, uncompressed header) for the v1 keyframe bitstream.</summary>
internal static class Av1KeyframeFraming
{
    /// <summary>
    /// The fixed part of a keyframe temporal unit for a <paramref name="width"/> x <paramref name="height"/> picture
    /// coded with the tile grid <paramref name="tiles"/> and shown at <paramref name="frameRateNum"/> /
    /// <paramref name="frameRateDen"/> frames per second: for every level the stream can signal, the Temporal
    /// Delimiter and Sequence Header OBUs, and the uncompressed frame header (<paramref name="bLen"/> bytes at
    /// <paramref name="bOffset"/>). Small, depends only on its arguments, and is uploaded to the accelerator where
    /// <see cref="Av1ObuAssembleKernel"/> picks the level the coded frame fits and adds the data-dependent Frame OBU
    /// size and the GPU-produced tile bytes.
    /// </summary>
    /// <remarks>
    /// Blob layout (<see cref="Av1ObuAssembleKernel"/> reads it): the level table, then the candidates' prefixes,
    /// then the uncompressed header at <paramref name="bOffset"/>. The table is little-endian 32-bit integers: the
    /// candidate count; for the fields the tiles' lengths decide, the bit in the uncompressed header where context_update_tile_id
    /// starts (0: one tile, no such fields), its bits, and whether it matters (the probabilities adapt); then per candidate, in order of preference, the largest Frame OBU length it allows, the
    /// offset of its prefix (temporal delimiter and sequence header OBUs) in the blob and the prefix's length. The
    /// last candidate (maximum parameters) allows any length.
    /// </remarks>
    internal static byte[] BuildFramingBlob(
        int width, int height, int baseQIndex, Av1TileLayout tiles, int frameRateNum, int frameRateDen, out int bOffset, out int bLen,
        Av1FilterLevels filter = default, Av1CdefChoice? cdef = null, Av1SequenceTools tools = Av1SequenceTools.None,
        Av1RestorationChoice restoration = default, Av1Probabilities probabilities = Av1Probabilities.Fixed, Av1StreamFormat format = default, bool allTypes = false,
        Av1FilmGrainParams? grain = null, Av1PlaneQuantizers quantizers = default, (int Width, int Height)? renderSize = null, bool ownProbabilities = false,
        (int Width, int Height)? largest = null, bool selectTransforms = false)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        var (mostWidth, mostHeight) = largest ?? (width, height);   // of all frames of the stream
        var candidates = BuildLevelCandidates(mostWidth, mostHeight, tiles, frameRateNum, frameRateDen, cdef != null, tools, format);
        var sh = SynthesizeSequenceHeader(BuildSequenceHeaderConfig(mostWidth, mostHeight, candidates[0].Signal, cdef != null, tools, format));
        var (uncompressedHeader, tileFieldsAt) = WriteUncompressedHeader(sh, width, height, baseQIndex, tiles, TileSizeBytes, filter, cdef, restoration, probabilities, allTypes, grain, quantizers, renderSize, ownProbabilities, format.SuperResolution, selectTransforms);

        int tableLen = LevelTableHeaderBytes + candidates.Count * LevelTableEntryBytes;
        bOffset = tableLen + candidates.Sum(c => c.Prefix.Length);
        bLen = uncompressedHeader.Length;
        var blob = new byte[bOffset + bLen];
        WriteInt32(blob, 0, candidates.Count);
        WriteTileFields(blob, tileFieldsAt, tiles, probabilities, format.TemporalLayers > 1 ? 0 : -1);
        int at = tableLen;
        for (int c = 0; c < candidates.Count; c++)
        {
            int entry = LevelTableHeaderBytes + c * LevelTableEntryBytes;
            WriteInt32(blob, entry, (int)Math.Min(candidates[c].MaxFrameObuBytes, int.MaxValue));
            WriteInt32(blob, entry + 4, at);
            WriteInt32(blob, entry + 8, candidates[c].Prefix.Length);
            Buffer.BlockCopy(candidates[c].Prefix, 0, blob, at, candidates[c].Prefix.Length);
            at += candidates[c].Prefix.Length;
        }
        Buffer.BlockCopy(uncompressedHeader, 0, blob, bOffset, bLen);
        return blob;
    }

    /// <summary>
    /// The framing blob (layout: <see cref="BuildFramingBlob"/>) of an inter frame's temporal unit: the Temporal Delimiter,
    /// then the Frame OBU with <see cref="BuildInterUncompressedHeader"/>. The level is the key frame's sequence header's, so
    /// there is one candidate without a size limit.
    /// </summary>
    internal static byte[] BuildInterFramingBlob(int width, int height, int baseQIndex, Av1TileLayout tiles, out int bOffset, out int bLen,
        Av1FilterLevels filter = default, Av1CdefChoice? cdef = null, Av1SequenceTools tools = Av1SequenceTools.None,
        Av1RestorationChoice restoration = default, Av1Probabilities probabilities = Av1Probabilities.Fixed, Av1StreamFormat format = default,
        Av1InterSyntax syntax = default, Av1OrderHints order = default, Av1FilmGrainParams? grain = null, int grainFrom = -1, Av1PlaneQuantizers quantizers = default,
        (int Width, int Height)? renderSize = null, (int Width, int Height)? largest = null, int sizeOf = 0)
    {
        var (mostWidth, mostHeight) = largest ?? (width, height);
        // the level fields do not appear in a frame header: any signal gives the same sequence header otherwise
        var sh = SynthesizeSequenceHeader(BuildSequenceHeaderConfig(mostWidth, mostHeight, new Av1LevelSignal(Av1Level.MaximumParameters, 0), cdef != null, tools, format));
        byte[] prefix = syntax.Slots.Follows ? System.Array.Empty<byte>() : Av1ObuWriter.EmitObu(Av1ObuType.TemporalDelimiter, ReadOnlySpan<byte>.Empty, hasSizeField: true);
        var (header, tileFieldsAt) = BuildInterUncompressedHeader(sh, width, height, baseQIndex, tiles, filter, cdef, restoration, probabilities, syntax, order, grain, grainFrom, quantizers, renderSize, format.SuperResolution, sizeOf);
        int at = LevelTableHeaderBytes + LevelTableEntryBytes;
        bOffset = at + prefix.Length;
        bLen = header.Length;
        var blob = new byte[bOffset + bLen];
        WriteInt32(blob, 0, 1);
        WriteTileFields(blob, tileFieldsAt, tiles, probabilities, format.TemporalLayers > 1 ? syntax.Slots.Layer : -1);
        WriteInt32(blob, LevelTableHeaderBytes, int.MaxValue);
        WriteInt32(blob, LevelTableHeaderBytes + 4, at);
        WriteInt32(blob, LevelTableHeaderBytes + 8, prefix.Length);
        Buffer.BlockCopy(prefix, 0, blob, at, prefix.Length);
        Buffer.BlockCopy(header, 0, blob, bOffset, header.Length);
        return blob;
    }

    /// <summary>
    /// The picture of a hidden frame in <paramref name="slot"/> is shown now (show_existing_frame): a frame header OBU of four bits, after a temporal delimiter unless
    /// <paramref name="follows"/>.
    /// </summary>
    internal static byte[] BuildShowExistingFrame(int slot, bool follows)
    {
        var bw = new Av1BitWriter();
        bw.WriteFlag(true);      // show_existing_frame
        bw.WriteBits(slot, 3);   // frame_to_show_map_idx (no frame ids, no decoder model)
        bw.WriteFlag(true);      // trailing_bits
        bw.ByteAlign();
        byte[] header = Av1ObuWriter.EmitObu(Av1ObuType.FrameHeader, bw.ToArray(), hasSizeField: true);
        return follows ? header : Av1ObuWriter.EmitObu(Av1ObuType.TemporalDelimiter, ReadOnlySpan<byte>.Empty, hasSizeField: true).Concat(header).ToArray();
    }

    private static void WriteTileFields(byte[] blob, int tileFieldsAt, Av1TileLayout tiles, Av1Probabilities probabilities, int temporalLayer)
    {
        WriteInt32(blob, 4, tileFieldsAt);
        WriteInt32(blob, 8, tiles.TileColsLog2 + tiles.TileRowsLog2);
        WriteInt32(blob, 12, probabilities == Av1Probabilities.Fixed ? 0 : 1);
        WriteInt32(blob, 16, temporalLayer < 0 ? -1 : temporalLayer << 5);   // obu_extension_header(): temporal_id, spatial_id (0)
    }

    /// <summary>Bytes of the candidate count, the tile fields' place and the Frame OBU's extension at the start of the framing blob.</summary>
    internal const int LevelTableHeaderBytes = 20;
    /// <summary>Bytes of one candidate's entry in the framing blob's level table (limit, prefix offset, prefix length).</summary>
    internal const int LevelTableEntryBytes = 12;

    private static void WriteInt32(byte[] buffer, int at, int value)
    {
        buffer[at] = (byte)value;
        buffer[at + 1] = (byte)(value >> 8);
        buffer[at + 2] = (byte)(value >> 16);
        buffer[at + 3] = (byte)(value >> 24);
    }

    // ------------------------------------------------------------------
    // Level candidates
    // ------------------------------------------------------------------

    /// <summary>
    /// One level / tier a keyframe stream can signal: its temporal unit prefix (Temporal Delimiter OBU, then the
    /// Sequence Header OBU signalling <paramref name="Signal"/>) and the largest Frame OBU, in bytes, with which the
    /// stream still conforms to it.
    /// </summary>
    internal readonly record struct LevelCandidate(Av1LevelSignal Signal, byte[] Prefix, long MaxFrameObuBytes);

    /// <summary>
    /// The levels and tiers a stream of <paramref name="width"/> x <paramref name="height"/> keyframes with the tile
    /// grid <paramref name="tiles"/>, shown at <paramref name="frameRateNum"/> / <paramref name="frameRateDen"/>
    /// frames per second, can signal (<see cref="Av1Level.Signals"/>: in order of preference, the last one maximum
    /// parameters), each with its prefix bytes and its frame size limit.
    /// </summary>
    internal static List<LevelCandidate> BuildLevelCandidates(int width, int height, Av1TileLayout tiles, int frameRateNum, int frameRateDen, bool cdef = false,
        Av1SequenceTools tools = Av1SequenceTools.None, Av1StreamFormat format = default)
    {
        var stream = new Av1LevelStream
        {
            SeqProfile = format.Profile, Width = width, Height = height, Tiles = tiles, FrameRateNum = frameRateNum, FrameRateDen = frameRateDen,
        };
        byte[] tdObu = Av1ObuWriter.EmitObu(
            Av1ObuType.TemporalDelimiter, ReadOnlySpan<byte>.Empty, hasSizeField: true);
        var list = new List<LevelCandidate>();
        foreach (var signal in Av1Level.Signals(stream))
        {
            byte[] shPayload = Av1SequenceHeaderWriter.EmitPayload(BuildSequenceHeaderConfig(width, height, signal, cdef, tools, format));
            byte[] shObu = Av1ObuWriter.EmitObu(Av1ObuType.SequenceHeader, shPayload, hasSizeField: true);
            var prefix = new byte[tdObu.Length + shObu.Length];
            Buffer.BlockCopy(tdObu, 0, prefix, 0, tdObu.Length);
            Buffer.BlockCopy(shObu, 0, prefix, tdObu.Length, shObu.Length);
            list.Add(new LevelCandidate(signal, prefix, Av1Level.MaxFrameObuBytes(signal, stream, prefix.Length)));
        }
        return list;
    }

    /// <summary>The first of <paramref name="candidates"/> that allows a Frame OBU of <paramref name="frameObuBytes"/> bytes (the last allows any).</summary>
    internal static LevelCandidate SelectLevelCandidate(List<LevelCandidate> candidates, long frameObuBytes)
    {
        foreach (var c in candidates)
            if (c.MaxFrameObuBytes >= frameObuBytes) return c;
        return candidates[^1];
    }

    // ------------------------------------------------------------------
    // Sequence header
    // ------------------------------------------------------------------

    /// <summary>The sequence header of this encoder's streams; <paramref name="cdef"/>: enable_cdef (every frame header then codes CDEF's parameters);
    /// <paramref name="tools"/>: its other switches; <paramref name="format"/>: what it says of the pictures.</summary>
    internal static Av1SequenceHeaderConfig BuildSequenceHeaderConfig(int width, int height, Av1LevelSignal level, bool cdef = false, Av1SequenceTools tools = Av1SequenceTools.None,
        Av1StreamFormat format = default)
    {
        return new Av1SequenceHeaderConfig
        {
            SeqProfile = format.Profile,
            SeqLevelIdx0 = level.SeqLevelIdx,
            SeqTier0 = level.SeqTier,
            MaxFrameWidth = width,
            MaxFrameHeight = height,
            BitDepth = format.BitDepth,
            Monochrome = format.Monochrome,
            StillPicture = format.StillPicture,
            SpatialLayers = Math.Max(1, format.SpatialLayers),   // (0: a default value of the struct)
            TemporalLayers = Math.Max(1, format.TemporalLayers),
            SubsamplingX = format.Chroma.SubsamplingX(),
            SubsamplingY = format.Chroma.SubsamplingY(),
            ColorRangeFull = format.FullRange,
            Use128x128Superblock = false,
            EnableFilterIntra = (tools & Av1SequenceTools.FilterIntra) != 0,
            EnableIntraEdgeFilter = (tools & Av1SequenceTools.EdgeFilter) != 0,
            EnableInterintraCompound = false,
            EnableMaskedCompound = (tools & Av1SequenceTools.MaskedCompound) != 0,
            EnableWarpedMotion = (tools & Av1SequenceTools.WarpedMotion) != 0,
            EnableDualFilter = (tools & Av1SequenceTools.DualFilters) != 0,
            EnableJntComp = (tools & Av1SequenceTools.DistanceWeights) != 0,
            EnableRefFrameMvs = (tools & Av1SequenceTools.EarlierVectors) != 0,
            EnableOrderHint = (tools & Av1SequenceTools.OrderHints) != 0,
            OrderHintBitsMinus1 = Av1OrderHints.Bits - 1,
            SeqChooseScreenContentTools = false,
            SeqForceScreenContentTools = (tools & Av1SequenceTools.Palette) != 0 ? 1 : 0,
            SeqChooseIntegerMv = (tools & Av1SequenceTools.Palette) == 0,   // with screen content tools: force_integer_mv 0 for every frame, no bit in its header
            SeqForceIntegerMv = 0,
            EnableSuperres = format.SuperResolution != 0 | format.Resizes,
            EnableCdef = cdef,
            EnableRestoration = (tools & Av1SequenceTools.Restoration) != 0,
            ColorDescriptionPresent = format.Color != null,
            ColorPrimaries = format.Color?.Primaries ?? 2,
            TransferCharacteristics = format.Color?.Transfer ?? 2,
            MatrixCoefficients = format.Color?.Matrix ?? 2,
            ChromaSamplePosition = 0,
            SeparateUvDeltas = !format.Monochrome && tools.HasFlag(Av1SequenceTools.SeparateChroma),   // a grey stream's header has no room for it, so its frames say nothing of V
            FilmGrainParamsPresent = format.FilmGrain,
        };
    }

    /// <summary>
    /// Hand-construct an <see cref="Av1SequenceHeader"/> that matches the values
    /// our SH writer emits. The downstream FH writer + tile encoder only read
    /// a small subset of these fields.
    /// </summary>
    internal static Av1SequenceHeader SynthesizeSequenceHeader(Av1SequenceHeaderConfig cfg)
    {
        return new Av1SequenceHeader
        {
            SeqProfile = cfg.SeqProfile,
            SeqLevelIdx0 = cfg.SeqLevelIdx0,
            SeqTier0 = cfg.SeqTier0,
            MaxFrameWidth = cfg.MaxFrameWidth,
            MaxFrameHeight = cfg.MaxFrameHeight,
            FrameWidthBitsMinus1 = Av1SequenceHeaderWriter.MinBitsForValue(cfg.MaxFrameWidth - 1) - 1,
            FrameHeightBitsMinus1 = Av1SequenceHeaderWriter.MinBitsForValue(cfg.MaxFrameHeight - 1) - 1,
            BitDepth = cfg.BitDepth,
            Monochrome = cfg.Monochrome,
            SubsamplingX = cfg.SubsamplingX,
            SubsamplingY = cfg.SubsamplingY,
            ColorRangeFull = cfg.ColorRangeFull,
            Use128x128Superblock = cfg.Use128x128Superblock,
            EnableFilterIntra = cfg.EnableFilterIntra,
            EnableIntraEdgeFilter = cfg.EnableIntraEdgeFilter,
            EnableInterintraCompound = cfg.EnableInterintraCompound,
            EnableMaskedCompound = cfg.EnableMaskedCompound,
            EnableWarpedMotion = cfg.EnableWarpedMotion,
            EnableDualFilter = cfg.EnableDualFilter,
            EnableOrderHint = cfg.EnableOrderHint,
            EnableJntComp = cfg.EnableJntComp,
            EnableRefFrameMvs = cfg.EnableRefFrameMvs,
            OrderHintBitsMinus1 = cfg.OrderHintBitsMinus1,
            SeqChooseScreenContentTools = cfg.SeqChooseScreenContentTools,
            SeqForceScreenContentTools = cfg.SeqChooseScreenContentTools ? 2 : cfg.SeqForceScreenContentTools,
            SeqChooseIntegerMv = cfg.SeqChooseIntegerMv,
            SeqForceIntegerMv = cfg.SeqChooseIntegerMv ? 2 : cfg.SeqForceIntegerMv,
            EnableSuperres = cfg.EnableSuperres,
            EnableCdef = cfg.EnableCdef,
            EnableRestoration = cfg.EnableRestoration,
            ColorDescriptionPresent = cfg.ColorDescriptionPresent,
            ColorPrimaries = cfg.ColorPrimaries,
            TransferCharacteristics = cfg.TransferCharacteristics,
            MatrixCoefficients = cfg.MatrixCoefficients,
            ChromaSamplePosition = cfg.ChromaSamplePosition,
            SeparateUvDeltas = cfg.SeparateUvDeltas,
            FilmGrainParamsPresent = cfg.FilmGrainParamsPresent,
            StillPicture = cfg.StillPicture,
            ReducedStillPictureHeader = false,
            FrameIdNumbersPresent = false,
            FrameIdLengthMinus7 = 0,
        };
    }

    // ------------------------------------------------------------------
    // Uncompressed header (mirrors Av1CompleteFrameHeaderParser bit-for-bit)
    // ------------------------------------------------------------------

    /// <summary>The uncompressed header of a key frame with fixed probabilities and no filters, whose tile sizes have <paramref name="tileSizeBytes"/> bytes.</summary>
    internal static byte[] BuildUncompressedHeader(Av1SequenceHeader sh, int width, int height, int baseQIndex, Av1TileLayout tiles, int tileSizeBytes = TileSizeBytes)
        => WriteUncompressedHeader(sh, width, height, baseQIndex, tiles, tileSizeBytes).Bytes;

    /// <summary>
    /// The uncompressed frame header for a frame coded with the tile grid <paramref name="tiles"/>, and where in it, in bits, the fields start that the
    /// tiles' lengths decide (<see cref="EmitTileInfo"/>; 0: none).
    /// </summary>
    private static (byte[] Bytes, int TileFieldsAt) WriteUncompressedHeader(
        Av1SequenceHeader sh, int width, int height, int baseQIndex, Av1TileLayout tiles, int tileSizeBytes, Av1FilterLevels filter = default,
        Av1CdefChoice? cdef = null, Av1RestorationChoice restoration = default, Av1Probabilities probabilities = Av1Probabilities.Fixed, bool allTypes = false,
        Av1FilmGrainParams? grain = null, Av1PlaneQuantizers quantizers = default, (int Width, int Height)? renderSize = null, bool ownProbabilities = false, int superResolution = 0,
        bool selectTransforms = false)
    {
        var bw = new Av1BitWriter();

        // ---- Prefix ----
        bw.WriteFlag(false); // show_existing_frame
        bw.WriteBits((int)Av1FrameType.KeyFrame, 2);
        bw.WriteFlag(true);  // show_frame
        // error_resilient_mode is implicit (true) for visible KeyFrame; no bit emitted.
        // disable_cdf_update = 1: tells the decoder NOT to adaptively update
        // CDFs after each symbol read. Our encoder uses the static default
        // CDFs (no adaptation). For the bitstream to round-trip with libaom /
        // libdav1d / ffmpeg, we MUST signal disable_cdf_update so the decoder
        // also keeps the CDFs frozen at the defaults. Without this flag, even
        // a 2-block frame produces a stream the decoder rejects (it expects
        // adapted CDFs that we never wrote).
        // The inter frame encoder's key frames adapt them (Av1Probabilities.Adapted), as the decoder does.
        bw.WriteFlag(probabilities == Av1Probabilities.Fixed); // disable_cdf_update
        // SH chose force=0 or 1 (no SELECT), so allow_screen_content_tools NOT emitted.
        // SH SCC=0, or seq_force_integer_mv=0, means force_integer_mv not emitted.
        // FrameIdNumbersPresent=false: no current_frame_id.
        // KeyFrame is not SwitchFrame, SH not reduced -&gt; emit frame_size_override.
        bool sized = (width, height) != (sh.MaxFrameWidth, sh.MaxFrameHeight);
        bw.WriteFlag(sized); // frame_size_override_flag: not as large as the sequence header says
        if (sh.EnableOrderHint) bw.WriteBits(0, sh.OrderHintBits);   // order_hint: the others count from here
        // KeyFrame visible: refresh_frame_flags is implicit 0xFF, no bit.

        // ---- Post-prefix ----
        if (sized) WriteFrameSize(bw, sh, width, height);
        WriteSuperResolution(bw, sh, superResolution);
        WriteRenderSize(bw, renderSize, width, height);
        if (sh.SeqForceScreenContentTools == 1 & superResolution == 0) bw.WriteFlag(false);   // allow_intrabc: only with screen content tools
        // disable_cdf_update=true -&gt; mightBwdAdapt=false -&gt; NO refresh_frame_context bit.
        // (libaom encoder gates this on `!disable_cdf_update`.)
        if (probabilities != Av1Probabilities.Fixed) bw.WriteFlag(ownProbabilities);   // disable_frame_end_update_cdf: 0, the frame's references keep its CDFs

        int tileFieldsAt = EmitTileInfoThroughTxMode(bw, tiles, tileSizeBytes, baseQIndex, filter, cdef, sh.EnableRestoration ? restoration : null, sh.Monochrome, sh.SubsamplingY == 0,
            selectTransforms: selectTransforms, quantizers: quantizers, separateChroma: sh.SeparateUvDeltas);

        // ---- reference_mode skipped: intra-only frame ----

        // ---- skip_mode skipped: skip_mode_allowed = false on intra frames ----

        // ---- warped_motion skipped: frame_might_allow_warped_motion = false on intra ----

        // ---- reduced_tx_set ----
        bw.WriteFlag(!allTypes);

        if (sh.FilmGrainParamsPresent) Av1FilmGrainSyntax.Write(bw, grain, sh, interFrame: false, -1);

        // Per AV1 spec sec 5.3.4 + 5.3.5, the Frame OBU lays out as:
        //   frame_header_obu (uncompressed_header)
        //   byte_alignment()
        //   tile_group_obu (tile_start_and_end_present_flag: one bit, 0, when the frame has more than one
        //                   tile, absent for a single tile; then byte_alignment(); then, per tile, a
        //                   tile_size_bytes-byte tile_size_minus_1 (not for the last tile) and the
        //                   entropy-coded tile bytes). The tile group is written by the caller.
        //
        // byte_alignment() is zero-pad to byte boundary; it does NOT emit a
        // trailing 1 bit (that's WriteTrailingBits, used by SH and standalone
        // FrameHeader OBUs but NOT by combined Frame OBU).
        bw.ByteAlign();
        return (bw.ToArray(), tileFieldsAt);
    }

    /// <summary>
    /// tile_info() through read_tx_mode(), the same for key and inter frames of this encoder (<paramref name="baseQIndex"/> 0: lossless): what the planes'
    /// quantizers have besides (<paramref name="quantizers"/>) and the segments (<paramref name="continued"/>: the frame goes on from its first reference), TX_MODE_LARGEST or TX_MODE_SELECT (<paramref name="selectTransforms"/>); the loop filter's levels, sharpness and deltas
    /// (<paramref name="filter"/>; no luma level: no filtering at all); CDEF's parameters when the sequence header enables it
    /// (<paramref name="cdef"/> not null): its damping and its strength sets (with one the blocks code no cdef_idx);
    /// loop restoration's when the sequence header enables that (<paramref name="restoration"/> not null). A <paramref name="monochrome"/> stream has none of it for
    /// chroma, one with <paramref name="chromaAsHigh"/> as luma (4:2:2, 4:4:4) units of one size in all planes. Returns what <see cref="EmitTileInfo"/> does.
    /// </summary>
    private static int EmitTileInfoThroughTxMode(Av1BitWriter bw, Av1TileLayout tiles, int tileSizeBytes, int baseQIndex, Av1FilterLevels filter = default,
        Av1CdefChoice? cdef = null, Av1RestorationChoice? restoration = null, bool monochrome = false, bool chromaAsHigh = false, bool selectTransforms = false,
        Av1PlaneQuantizers quantizers = default, bool separateChroma = false, bool continued = false)
    {
        // ---- Tile info (Av1CompleteFrameHeaderParser.ReadTileInfo) ----
        int tileFieldsAt = EmitTileInfo(bw, tiles, tileSizeBytes);

        // ---- Quantization ----
        bw.WriteBits(baseQIndex & 0xFF, 8);
        void Delta(int value)   // delta_coded, then delta_q in seven bits
        {
            bw.WriteFlag(value != 0);
            if (value != 0) bw.WriteBits(value & 127, 7);
        }
        var deltas = baseQIndex == 0 ? default : quantizers.Deltas;   // with any of them the frame were not lossless
        Delta(deltas.YDc);
        if (!monochrome)
        {
            if (separateChroma) bw.WriteFlag(deltas.Separate);   // diff_uv_delta
            Delta(deltas.UDc);
            Delta(deltas.UAc);
            if (separateChroma && deltas.Separate)
            {
                Delta(deltas.VDc ?? deltas.UDc);
                Delta(deltas.VAc ?? deltas.UAc);
            }
        }
        var matrices = quantizers.LevelsAt(baseQIndex);
        bw.WriteFlag(matrices != null);   // using_qmatrix
        if (matrices is { } level)
        {
            bw.WriteBits(level.Y, 4);
            bw.WriteBits(level.U, 4);
            if (separateChroma) bw.WriteBits(level.V, 4);
        }

        // ---- Segmentation ----
        var segments = baseQIndex == 0 ? null : quantizers.Segments;
        bw.WriteFlag(segments != null); // seg.enabled
        if (segments != null)
        {
            // without a frame to go on from all of it is said
            bool says = !continued || !quantizers.SegmentsHeld;
            if (continued)
            {
                bool map = quantizers.SegmentMap != Av1SegmentMap.AsLast;
                bw.WriteFlag(map);    // segmentation_update_map
                if (map) bw.WriteFlag(quantizers.SegmentMap == Av1SegmentMap.AgainstLast);   // segmentation_temporal_update
                bw.WriteFlag(says);   // segmentation_update_data: not where the frame's first reference has the same features
            }
            for (int s = 0; says && s < Av1Segments.Count; s++)
                for (int feature = 0; feature < Decoder.Av1FrameHeader.SegLvlMax; feature++)
                {
                    bool has = (segments.Mask[s] >> feature & 1) != 0;
                    bw.WriteFlag(has);   // feature_enabled, then its value: the quantizer's and the filter levels' with a sign, a reference in three bits, the others have none
                    int bits = feature == 0 ? 9 : feature < 5 ? 7 : feature == 5 ? 3 : 0;
                    if (has && bits > 0) bw.WriteBits(segments.Data[s * Decoder.Av1FrameHeader.SegLvlMax + feature] & ((1 << bits) - 1), bits);
                }
        }

        // a lossless frame codes nothing of what follows: no delta_q, no filter (its reconstruction is the source), and its transforms are 4x4
        if (baseQIndex == 0) return tileFieldsAt;

        // ---- delta_q / delta_lf (gated on baseQIndex &gt; 0) ----
        bw.WriteFlag(quantizers.Superblocks.QuantizerStep != 0); // delta_q_present_flag
        if (quantizers.Superblocks is { QuantizerStep: not 0 } superblocks)
        {
            bw.WriteBits(System.Numerics.BitOperations.Log2((uint)superblocks.QuantizerStep), 2);   // delta_q_res
            bw.WriteFlag(superblocks.FilterStep != 0);   // delta_lf_present_flag
            if (superblocks.FilterStep != 0)
            {
                bw.WriteBits(System.Numerics.BitOperations.Log2((uint)superblocks.FilterStep), 2);   // delta_lf_res
                bw.WriteFlag(superblocks.FilterLevelsApart);   // delta_lf_multi
            }
        }

        // ---- Loop filter (skipped when allow_intrabc, which does not apply here) ----
        bw.WriteBits(filter.Vertical, 6); // filter_level[0]: vertical edges (0 and 0: the filter is off)
        bw.WriteBits(filter.Horizontal, 6); // filter_level[1]: horizontal edges
        if (!filter.IsOff & !monochrome)   // the chroma levels are coded only when a luma level is not 0
        {
            bw.WriteBits(filter.U, 6); // filter_level_u
            bw.WriteBits(filter.V, 6); // filter_level_v
        }
        bw.WriteBits(filter.Options?.Sharpness ?? 0, 3); // sharpness_level
        bool filterDeltas = filter.Options is { HasDeltas: true };
        bw.WriteFlag(filterDeltas); // mode_ref_delta_enabled
        if (filterDeltas)
        {
            // a decoder comes with the deltas of the frame's first reference, or with its own: the frames of this encoder all have the same, and those that differ from a decoder's own are always said
            int[] wanted = filter.Options!.Deltas, own = Decoder.Av1FrameHeaderReader.DefaultRefDeltas().Concat(new int[2]).ToArray();
            bool update = !wanted.SequenceEqual(own);
            bw.WriteFlag(update); // mode_ref_delta_update
            for (int i = 0; update && i < wanted.Length; i++)
            {
                bw.WriteFlag(wanted[i] != own[i]); // update_ref_delta[i], then update_mode_delta[i]
                if (wanted[i] != own[i]) bw.WriteBits(wanted[i] & 127, 7);
            }
        }

        // ---- CDEF ----
        if (cdef is Av1CdefChoice c)
        {
            bw.WriteBits(c.Damping - 3, 2);           // cdef_damping_minus_3
            bw.WriteBits(c.Bits, 2);                  // cdef_bits
            foreach (var set in c.Sets)
            {
                bw.WriteBits(set.YPri, 4);                // cdef_y_pri_strength[i]
                bw.WriteBits(set.YSec == 4 ? 3 : set.YSec, 2);   // cdef_y_sec_strength[i]: 3 codes 4
                if (monochrome) continue;
                bw.WriteBits(set.UvPri, 4);               // cdef_uv_pri_strength[i]
                bw.WriteBits(set.UvSec == 4 ? 3 : set.UvSec, 2);
            }
        }

        // ---- Loop restoration (lr_params) ----
        if (restoration is Av1RestorationChoice r)
        {
            foreach (int type in monochrome ? new[] { r.Y } : new[] { r.Y, r.U, r.V })
                bw.WriteBits(type == 0 ? 0 : type == 3 ? 1 : type + 1, 2);   // lr_type: 0 none, 1 switchable, 2 Wiener, 3 self-guided
            if (r.Any)
            {
                bw.WriteFlag(r.UnitSize > 64);        // lr_unit_shift: larger than 64
                if (r.UnitSize > 64) bw.WriteFlag(r.UnitSize == 256);   // lr_unit_extra_shift: 256 (else 128)
                if ((r.U | r.V) != 0 & !chromaAsHigh) bw.WriteFlag(true);   // lr_uv_shift: units of half the size where chroma is subsampled both ways
            }
        }

        // ---- tx_mode ----
        bw.WriteFlag(selectTransforms);   // tx_mode_select: TX_MODE_SELECT, else TX_MODE_LARGEST
        return tileFieldsAt;
    }

    /// <summary>
    /// The uncompressed header of an inter frame (AV1 spec 5.9.2) for the sequence header of
    /// <see cref="BuildSequenceHeaderConfig"/> (no order hints, no frame ids, force_integer_mv = 0 with
    /// screen content tools or without): shown or hidden, with fixed probabilities error_resilient_mode = 1 (primary_ref_frame NONE: the default CDFs, as
    /// the frame's disable_cdf_update keeps them), its references and the one slot it refreshes as <paramref name="syntax"/> names them,
    /// one reference a block or two, vectors and interpolation filters as <paramref name="syntax"/> says, plain, overlapped or warped block motion as it says, and its global motion.
    /// </summary>
    private static (byte[] Bytes, int TileFieldsAt) BuildInterUncompressedHeader(
        Av1SequenceHeader sh, int width, int height, int baseQIndex, Av1TileLayout tiles, Av1FilterLevels filter = default,
        Av1CdefChoice? cdef = null, Av1RestorationChoice restoration = default, Av1Probabilities probabilities = Av1Probabilities.Fixed, Av1InterSyntax syntax = default,
        Av1OrderHints order = default, Av1FilmGrainParams? grain = null, int grainFrom = -1, Av1PlaneQuantizers quantizers = default, (int Width, int Height)? renderSize = null, int superResolution = 0, int sizeOf = 0)
    {
        var bw = new Av1BitWriter();
        bw.WriteFlag(false);                            // show_existing_frame
        bool intra = syntax.Kind == Av1BetweenKind.IntraOnly, switches = syntax.Kind == Av1BetweenKind.Switch;
        bw.WriteBits((int)(intra ? Av1FrameType.IntraOnlyFrame : switches ? Av1FrameType.SwitchFrame : Av1FrameType.InterFrame), 2);  // frame_type
        bw.WriteFlag(!syntax.Slots.Hidden);             // show_frame
        if (syntax.Slots.Hidden) bw.WriteFlag(true);    // showable_frame
        bool isFixed = probabilities == Av1Probabilities.Fixed;
        bool resilient = isFixed | syntax.Resilient | switches;
        if (!switches) bw.WriteFlag(resilient);         // error_resilient_mode
        bw.WriteFlag(isFixed);                          // disable_cdf_update
        bool sized = switches | (width, height) != (sh.MaxFrameWidth, sh.MaxFrameHeight);
        if (!switches) bw.WriteFlag(sized);             // frame_size_override_flag: a switch frame always says its size
        if (sh.EnableOrderHint) bw.WriteBits(Av1OrderHints.Coded(order.Own), sh.OrderHintBits);
        // primary_ref_frame: NONE in an intra frame or when error resilient, no bits; else LAST_FRAME's place in ref_frame_idx, or 7: NONE
        if (!resilient & !intra) bw.WriteBits(probabilities == Av1Probabilities.Continued ? 0 : 7, 3);
        // refresh_frame_flags: its slot, if it takes one; all for a switch frame, which does not say it, and all but one, which no frame after it refers to, for an intra-only one, which must not take all
        if (!switches) bw.WriteBits(intra ? 0xFF ^ 1 << SlotLeft(syntax.Slots.Target) : syntax.Slots.Kept ? 1 << syntax.Slots.Target : 0, 8);
        if (sh.EnableOrderHint)
        {
            for (int slot = 0; resilient && slot < 8; slot++) bw.WriteBits(Av1OrderHints.Coded(order.Slots[slot]), sh.OrderHintBits);   // ref_order_hint, error resilient
            if (!intra) bw.WriteFlag(false);            // frame_refs_short_signaling
        }
        // ref_frame_idx[LAST .. ALTREF]
        for (int rf = 1; rf < 8 & !intra; rf++)
            bw.WriteBits(rf == Av1InterEncodeKernels.OlderFrame ? syntax.Slots.Older : rf == Av1InterEncodeKernels.AheadFrame ? syntax.Slots.Ahead : syntax.Slots.Last, 3);
        // frame_size_with_refs(): the first reference that is as large, and to be shown as large; else, or where that cannot be said, frame_size(), without an override only the superres bits,
        // and render_size()
        bool named = sized & !resilient & !intra & sizeOf > 0;
        if (sized & !resilient & !intra)
            for (int rf = 1; rf <= (named ? sizeOf : 7); rf++) bw.WriteFlag(named & rf == sizeOf);   // found_ref
        if (sized & !named) WriteFrameSize(bw, sh, width, height);
        WriteSuperResolution(bw, sh, superResolution);
        if (!named) WriteRenderSize(bw, renderSize, width, height);
        if (intra)
        {
            if (sh.SeqForceScreenContentTools == 1 & superResolution == 0) bw.WriteFlag(false);   // allow_intrabc
        }
        else
        {
            bw.WriteFlag(syntax.HighPrecision);             // allow_high_precision_mv
            bool everyBlocks = syntax.Filter == Av1InterEncodeKernels.SwitchableFilter;
            bw.WriteFlag(everyBlocks);                      // is_filter_switchable
            if (!everyBlocks) bw.WriteBits(syntax.Filter, 2);   // interpolation_filter
            bw.WriteFlag(syntax.Overlaps);                  // is_motion_mode_switchable
        }
        if (!resilient & !intra & sh.EnableRefFrameMvs) bw.WriteFlag(syntax.EarlierVectors);   // use_ref_frame_mvs: not where error resilient
        if (!isFixed) bw.WriteFlag(syntax.OwnProbabilities);   // disable_frame_end_update_cdf

        int tileFieldsAt = EmitTileInfoThroughTxMode(bw, tiles, TileSizeBytes, baseQIndex, filter, cdef, sh.EnableRestoration ? restoration : null, sh.Monochrome, sh.SubsamplingY == 0,
            syntax.SelectTransforms, quantizers, sh.SeparateUvDeltas, probabilities == Av1Probabilities.Continued);

        if (!intra) bw.WriteFlag(syntax.Pairs);         // reference_select (frame_reference_mode)
        // skip_mode_present: allowed with order hints and two references that differ, as those of pairs always do (SkipModeFrame: LAST_FRAME, the nearest before, and the nearest ahead or,
        // where none is, the older one: the pairs' own two)
        if (sh.EnableOrderHint & syntax.Pairs) bw.WriteFlag(syntax.SkipModes);
        if (!resilient & !intra & sh.EnableWarpedMotion) bw.WriteFlag(syntax.Warps);   // allow_warped_motion: not where error resilient
        bw.WriteFlag(!syntax.AllTypes);                 // reduced_tx_set
        if (!intra) (syntax.Models ?? Av1GlobalModels.None).Write(bw, (resilient ? null : syntax.ModelsBefore) ?? Av1GlobalModels.None);   // global_motion_params
        if (sh.FilmGrainParamsPresent) Av1FilmGrainSyntax.Write(bw, grain, sh, interFrame: syntax.Kind == Av1BetweenKind.Inter, grainFrom);   // (hidden frames too: they are showable)
        bw.ByteAlign();                                 // byte_alignment() before the tile group (Frame OBU)
        return (bw.ToArray(), tileFieldsAt);
    }

    /// <summary>The slot that an intra-only frame in <paramref name="target"/> leaves as it is.</summary>
    internal static int SlotLeft(int target) => (target + 1) & 7;

    /// <summary>frame_width_minus_1 and frame_height_minus_1.</summary>
    private static void WriteFrameSize(Av1BitWriter bw, Av1SequenceHeader sh, int width, int height)
    {
        bw.WriteBits(width - 1, sh.FrameWidthBitsMinus1 + 1);
        bw.WriteBits(height - 1, sh.FrameHeightBitsMinus1 + 1);
    }

    /// <summary>superres_params(): how much of the width is coded; no bits in a sequence without super-resolution.</summary>
    private static void WriteSuperResolution(Av1BitWriter bw, Av1SequenceHeader sh, int denominator)
    {
        if (!sh.EnableSuperres) return;
        bw.WriteFlag(denominator != 0);                           // use_superres
        if (denominator != 0) bw.WriteBits(denominator - 9, 3);   // coded_denom
    }

    /// <summary>render_size(): the size the picture is meant to be shown at, where it is not the coded one.</summary>
    private static void WriteRenderSize(Av1BitWriter bw, (int Width, int Height)? render, int width, int height)
    {
        bool differs = render is { } r && r != (width, height);
        bw.WriteFlag(differs);   // render_and_frame_size_different
        if (!differs) return;
        bw.WriteBits(render!.Value.Width - 1, 16);
        bw.WriteBits(render.Value.Height - 1, 16);
    }

    /// <summary>The most bytes a <c>tile_size_minus_1</c> field can have. A frame's have as many as its largest tile needs (<see cref="TileSizeBytesFor"/>).</summary>
    internal const int TileSizeBytes = 4;

    /// <summary>The bytes of every <c>tile_size_minus_1</c> field of a frame whose largest value is <paramref name="largestSizeMinus1"/> (the last tile codes none).</summary>
    internal static int TileSizeBytesFor(int largestSizeMinus1)
        => largestSizeMinus1 < 1 << 8 ? 1 : largestSizeMinus1 < 1 << 16 ? 2 : largestSizeMinus1 < 1 << 24 ? 3 : 4;

    /// <summary>
    /// AV1 <c>tile_info()</c> with uniform tile spacing for the grid <paramref name="tiles"/>: the increment bits up
    /// to TileColsLog2 / TileRowsLog2 (a run of ones, then a zero unless the maximum is reached), and, when there is
    /// more than one tile column or row, context_update_tile_id (0) and tile_size_bytes_minus_1. Returns the bit where these two start (0: one tile),
    /// for who learns the tiles' lengths later (<see cref="Av1ObuAssembleKernel"/>).
    /// </summary>
    private static int EmitTileInfo(Av1BitWriter bw, Av1TileLayout tiles, int tileSizeBytes)
    {
        bw.WriteFlag(true); // uniform_tile_spacing_flag

        for (int k = tiles.MinLog2TileCols; k < tiles.MaxLog2TileCols; k++)
        {
            bool increment = k < tiles.TileColsLog2;
            bw.WriteBits(increment ? 1 : 0, 1);   // increment_tile_cols_log2
            if (!increment) break;
        }
        for (int k = tiles.MinLog2TileRows; k < tiles.MaxLog2TileRows; k++)
        {
            bool increment = k < tiles.TileRowsLog2;
            bw.WriteBits(increment ? 1 : 0, 1);   // increment_tile_rows_log2
            if (!increment) break;
        }

        if (tiles.TileColsLog2 == 0 && tiles.TileRowsLog2 == 0) return 0;
        int at = bw.BitPosition;
        bw.WriteBits(0, tiles.TileColsLog2 + tiles.TileRowsLog2); // context_update_tile_id
        bw.WriteBits(tileSizeBytes - 1, 2);                        // tile_size_bytes_minus_1
        return at;
    }

    internal static int TileLog2(int blkSize, int target) => Av1TileLayout.TileLog2(blkSize, target);
}

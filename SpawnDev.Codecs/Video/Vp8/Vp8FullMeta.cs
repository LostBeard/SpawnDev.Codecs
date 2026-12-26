// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Shared constants of the full-syntax VP8 decoders (Vp8FullKeyframeDecoderGpu, Vp8DecoderGpu): the layout of the small
// "meta" int block that carries the parsed frame header and the error state between kernels, the persistent entropy and
// segment / loop-filter state an inter frame inherits, the macroblock record layout, and the error codes. A kernel and the
// host cannot disagree about a slot because both use these names.

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Why a VP8 keyframe could not be decoded. The value is also what the kernels store in the meta block.</summary>
public enum Vp8DecodeError
{
    /// <summary>No error.</summary>
    None = 0,
    /// <summary>Fewer than the 10 bytes of the uncompressed keyframe header.</summary>
    TooShort = 1,
    /// <summary>The frame tag says inter frame; only keyframes decode here.</summary>
    NotKeyFrame = 2,
    /// <summary>The 9D 01 2A start code is missing.</summary>
    BadStartCode = 3,
    /// <summary>The picture width or height is zero.</summary>
    ZeroSize = 4,
    /// <summary>The frame tag version is above 3 (libwebp rejects it too).</summary>
    UnsupportedVersion = 5,
    /// <summary>The first partition size in the frame tag exceeds the frame.</summary>
    FirstPartitionExceedsFrame = 6,
    /// <summary>The first partition (frame header + macroblock modes) ended before the data the macroblocks need.</summary>
    FirstPartitionTruncated = 7,
    /// <summary>The token partition size table does not fit in the data after the first partition.</summary>
    PartitionTableTruncated = 8,
    /// <summary>A token partition declares a size that runs past the end of the frame.</summary>
    TokenPartitionExceedsFrame = 9,
    /// <summary>A token partition ended before the coefficients of its macroblock rows.</summary>
    TokenPartitionTruncated = 10,
    /// <summary>An inter frame arrived before any key frame (a VP8 stream must start with a complete key frame).</summary>
    NoKeyFrame = 11,
    /// <summary>An inter frame behind a frame that did not decode: it would predict from pictures that are not those of its stream. The stream goes on at the next key frame.</summary>
    AfterDamage = 12,
}

/// <summary>A VP8 keyframe is malformed or truncated; <see cref="Error"/> says exactly how.</summary>
public sealed class Vp8DecodeException : Exception
{
    /// <summary>The specific failure.</summary>
    public Vp8DecodeError Error { get; }

    /// <summary>Create the exception.</summary>
    public Vp8DecodeException(Vp8DecodeError error, string message) : base(message) { Error = error; }

    internal static Vp8DecodeException From(Vp8DecodeError error) => new(error, error switch
    {
        Vp8DecodeError.TooShort => "VP8 keyframe must be at least 10 bytes (uncompressed header).",
        Vp8DecodeError.NotKeyFrame => "Not a VP8 key frame.",
        Vp8DecodeError.BadStartCode => "VP8 key-frame start code (9D 01 2A) missing.",
        Vp8DecodeError.ZeroSize => "VP8 keyframe signals a zero-sized picture.",
        Vp8DecodeError.UnsupportedVersion => "VP8 frame version above 3.",
        Vp8DecodeError.FirstPartitionExceedsFrame => "VP8 first partition size exceeds the frame length.",
        Vp8DecodeError.FirstPartitionTruncated => "VP8 first partition (header + macroblock modes) is truncated.",
        Vp8DecodeError.PartitionTableTruncated => "VP8 token partition size table is truncated.",
        Vp8DecodeError.TokenPartitionExceedsFrame => "VP8 token partition size exceeds the frame length.",
        Vp8DecodeError.TokenPartitionTruncated => "VP8 token partition is truncated (coefficient data ends early).",
        Vp8DecodeError.NoKeyFrame => "VP8 stream must start with a key frame (an inter frame came first).",
        Vp8DecodeError.AfterDamage => "VP8 frame before this one did not decode; the stream goes on at the next key frame.",
        _ => "VP8 decode error " + (int)error,
    });
}

/// <summary>Slots of the meta int block of the full keyframe decoder.</summary>
internal static class Vp8FullMeta
{
    public const int Size = 128;

    /// <summary>Wavefront schedule: macroblock (row, col) runs on diagonal col + WaveRowWeight * row. 2 is the smallest weight that keeps the above-right neighbour (row-1, col+1) on an earlier diagonal.</summary>
    public const int WaveRowWeight = 2;

    public const int Error = 0;            // Vp8DecodeError, written by the kernels (first error wins)
    public const int Width = 1;
    public const int Height = 2;
    public const int MbCols = 3;
    public const int MbRows = 4;
    public const int FrameLength = 5;      // valid bytes in the encoded buffer
    public const int FirstPartLen = 6;
    public const int SegEnabled = 7;
    public const int SegUpdateMap = 8;
    public const int SegAbs = 9;
    public const int SegQ = 10;            // 4
    public const int SegLf = 14;           // 4
    public const int SegTreeProb = 18;     // 3
    public const int FilterType = 21;      // 0 normal, 1 simple
    public const int FilterLevel = 22;
    public const int Sharpness = 23;
    public const int LfDeltaEnabled = 24;
    public const int RefLfDelta = 25;      // 4
    public const int ModeLfDelta = 29;     // 4
    public const int Log2Parts = 33;
    public const int NumParts = 34;
    public const int MbNoSkipCoeff = 35;
    public const int ProbSkipFalse = 36;
    public const int Dequant = 40;         // 4 segments x 6: y1dc y1ac y2dc y2ac uvdc uvac  (40..63)

    // Set by the host before the header kernel.
    public const int HeaderStart = 64;     // byte where the bool-coded header starts: 10 on a key frame, 3 on an inter frame
    public const int KeyFrame = 65;        // 1 key frame, 0 inter frame
    public const int McFilter = 66;        // 0 six-tap, 1 bilinear (frame tag versions 1..3)
    public const int FullPixel = 67;       // 1: chroma motion vectors are full-pixel (version 3)

    // Written by the header kernel (inter-frame header, RFC 6386 sections 9.7 - 9.10, 19.2).
    public const int ProbIntra = 68;
    public const int ProbLast = 69;
    public const int ProbGolden = 70;
    public const int SignBiasGolden = 71;
    public const int SignBiasAlt = 72;
    public const int RefreshGolden = 73;
    public const int RefreshAlt = 74;
    public const int CopyToGolden = 75;    // 0 none, 1 last frame, 2 alt-ref frame
    public const int CopyToAlt = 76;       // 0 none, 1 last frame, 2 golden frame
    public const int RefreshLast = 77;
    public const int RefreshEntropy = 78;
    public const int ClampingType = 79;    // key frames: 1 = no value of the pictures needs clamping (ffmpeg takes them as full range)

    // The bool decoder states (partition 0, then up to 8 token partitions) live in their own int buffer so that a
    // kernel that handles one macroblock row can pick its decoder up and put it back (long loops stay chunked).
    public const int BdStateInts = 8;      // Pos End Value Range BitCount Shifts Len Err
    public const int BdCount = 9;
}

/// <summary>
/// The entropy context a frame inherits from the one before (libvpx FRAME_CONTEXT fc), in one byte buffer of 2 x
/// <see cref="Size"/>: the live context at 0 and the copy saved by a frame with refresh_entropy_probs = 0 (libvpx lfc) at
/// <see cref="Saved"/>, put back before the next frame's header is parsed. A key frame resets the live context to the defaults.
/// </summary>
internal static class Vp8FullContext
{
    public const int Coef = 0;             // 4 x 8 x 3 x 11 coefficient probabilities
    public const int YMode = 1056;         // 4 inter-frame luma mode probabilities
    public const int UvMode = 1060;        // 3 inter-frame chroma mode probabilities
    public const int Mv = 1063;            // 2 x 19 motion vector probabilities (row, then column)
    public const int MvComponent = 19;     // is_short, sign, 7 short-tree, 10 long-bit probabilities
    public const int Size = 1104;
    public const int Saved = Size;
}

/// <summary>Segment and loop-filter delta values an inter frame inherits (int buffer; a key frame resets them).</summary>
internal static class Vp8FullPersist
{
    public const int SegQ = 0;             // 4
    public const int SegLf = 4;            // 4
    public const int SegAbs = 8;
    public const int RefLfDelta = 9;       // 4: intra, last, golden, alt-ref
    public const int ModeLfDelta = 13;     // 4: B_PRED, ZEROMV, NEAREST/NEAR/NEWMV, SPLITMV
    public const int RestorePending = 17;  // the previous frame saved the entropy context: put it back first
    public const int Size = 32;
}

/// <summary>Per-macroblock record (bytes) written by the mode kernel and read by the later kernels.</summary>
internal static class Vp8MbRecord
{
    public const int Size = 24;
    public const int YMode = 0;            // 0 DC, 1 V, 2 H, 3 TM, 4 B_PRED, 5 NEARESTMV, 6 NEARMV, 7 ZEROMV, 8 NEWMV, 9 SPLITMV
    public const int UvMode = 1;           // 0 DC, 1 V, 2 H, 3 TM
    public const int Segment = 2;          // 0..3; an inter frame that does not update the map keeps the previous frame's
    public const int Skip = 3;             // mb_skip_coeff as signalled
    public const int BModes = 4;           // 16 sub-block modes (implied ones for non-B_PRED macroblocks)
    public const int HasCoef = 20;         // any block of the macroblock has a non-zero end-of-block position
    public const int RefFrame = 21;        // 0 intra, 1 last, 2 golden, 3 alt-ref
    public const int NeedClamp = 22;       // a motion vector points past the edges + 16 pixels (libvpx need_to_clamp_mvs)
    public const int Partitioning = 23;    // SPLITMV: 0 16x8, 1 8x16, 2 8x8, 3 4x4

    public const int BPred = 4;
    public const int NearestMv = 5;
    public const int NearMv = 6;
    public const int ZeroMv = 7;
    public const int NewMv = 8;
    public const int SplitMv = 9;
}

/// <summary>
/// Layout of one frame buffer in a pool of frames (Vp8DecoderGpu): macroblock-aligned Y, then U, then V, each plane starting
/// on a 256-byte boundary. WebGPU binds a sub-range of a buffer from an offset rounded down to its 256-byte storage alignment
/// and refuses two read-write bindings of one buffer whose ranges overlap, so planes packed back to back (Y, U, V bound as
/// three views by the reconstruction and loop-filter kernels) would collide.
/// </summary>
internal static class Vp8FrameLayout
{
    public static long Align(long n) => (n + 255) & ~255L;
    public static long LumaSize(int mbCols, int mbRows) => (long)mbCols * 16 * mbRows * 16;
    public static long ChromaSize(int mbCols, int mbRows) => (long)mbCols * 8 * mbRows * 8;
    public static long UOffset(int mbCols, int mbRows) => Align(LumaSize(mbCols, mbRows));
    public static long VOffset(int mbCols, int mbRows) => UOffset(mbCols, mbRows) + Align(ChromaSize(mbCols, mbRows));
    public static long FrameBytes(int mbCols, int mbRows) => VOffset(mbCols, mbRows) + Align(ChromaSize(mbCols, mbRows));
}

/// <summary>
/// Motion vectors per macroblock (int buffer, <see cref="Stride"/> ints each): the 16 luma sub-block vectors, then the
/// macroblock vector (libvpx mbmi.mv; for SPLITMV the last sub-block's). Each packs a libvpx int_mv: row in the low 16 bits,
/// column in the high 16, both signed, in quarter pixels x 2 (eighth-pixel units). Intra macroblocks hold zeros.
/// </summary>
internal static class Vp8MvRecord
{
    public const int Stride = 17;
    public const int Mb = 16;

    public static int Pack(int row, int col) => (row & 0xFFFF) | (col << 16);
    public static int Row(int mv) => (mv << 16) >> 16;
    public static int Col(int mv) => mv >> 16;
}

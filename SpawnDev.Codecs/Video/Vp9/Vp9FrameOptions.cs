// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.

using SpawnDev.Codecs.Video.Vp9.Decoder;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>
/// The settings of VP9's loop filter besides its level (which the encoder chooses for each frame, by trying it with these settings): the sharpness, and what is added
/// to the level of a block by the picture it predicts from and by its vector. The deltas count twice in frames whose level is 32 or more.
/// </summary>
public sealed class Vp9FilterOptions
{
    /// <summary>0 (the default) .. 7: the higher, the more of the detail next to an edge stays as it is.</summary>
    public int Sharpness { get; init; }

    /// <summary>What is added to the level of intra blocks, and of those that predict from LAST, GOLDEN and ALTREF: four values, -63 .. 63 (libvpx: 1, 0, -1, -1). Null: nothing.</summary>
    public int[]? ReferenceDeltas { get; init; }

    /// <summary>What is added to the level of inter blocks coded with the zero vector, and of the other inter blocks: two values, -63 .. 63. Null: nothing.</summary>
    public int[]? ModeDeltas { get; init; }

    internal bool HasDeltas => (ReferenceDeltas ?? ModeDeltas) != null;

    internal Vp9LoopFilterInfo Info(int level) => new(level, Sharpness, HasDeltas, HasDeltas, ReferenceDeltas ?? new int[4], ModeDeltas ?? new int[2]);

    internal void Check()
    {
        if (Sharpness is < 0 or > 7) throw new ArgumentOutOfRangeException(nameof(Sharpness), "The VP9 loop filter's sharpness is 0 .. 7.");
        if (ReferenceDeltas is { } r && (r.Length != 4 || r.Any(d => d is < -63 or > 63)) || ModeDeltas is { } m && (m.Length != 2 || m.Any(d => d is < -63 or > 63)))
            throw new ArgumentException("The VP9 loop filter has four reference and two mode deltas, each -63 .. 63.");
    }
}

/// <summary>What is added to a VP9 frame's quantizer index for luma DC, chroma DC and chroma AC (-15 .. 15); luma AC has the index itself.</summary>
public readonly record struct Vp9QuantizerDeltas(int YDc = 0, int UvDc = 0, int UvAc = 0)
{
    internal void Check()
    {
        if (YDc is < -15 or > 15 || UvDc is < -15 or > 15 || UvAc is < -15 or > 15)
            throw new ArgumentOutOfRangeException(nameof(Vp9QuantizerDeltas), "VP9 quantizer deltas are -15 .. 15.");
    }
}

/// <summary>The three pictures a VP9 inter frame can predict from.</summary>
internal enum Vp9Reference
{
    /// <summary>LAST: usually the frame before.</summary>
    Last = 0,
    /// <summary>GOLDEN: an older one.</summary>
    Golden = 1,
    /// <summary>ALTREF: another older one, or a later one that was coded ahead as a hidden frame.</summary>
    AltRef = 2,
}

/// <summary>What a frame that is no key frame does besides showing its picture (<see cref="Vp9EncoderGpu.Frame"/>). A key frame is always shown and becomes every reference.</summary>
internal sealed class Vp9FrameOptions
{
    /// <summary>False: a decoder shows nothing for this frame; later frames can predict from it, and <see cref="Vp9EncoderGpu.ShowReference"/> shows it when its time comes.</summary>
    public bool Show { get; init; } = true;

    /// <summary>Whether the frame becomes LAST (true, the default), GOLDEN, ALTREF. None of them: no later frame can predict from it.</summary>
    public bool RefreshLast { get; init; } = true;

    /// <inheritdoc cref="RefreshLast"/>
    public bool RefreshGolden { get; init; }

    /// <inheritdoc cref="RefreshLast"/>
    public bool RefreshAltRef { get; init; }

    /// <summary>
    /// Vectors into GOLDEN point the other way in time than those into LAST (GOLDEN is a later picture): a neighbour's vector is turned round before it predicts
    /// one into a reference of another sign bias. Error resilient frames have no sign biases, whatever is asked here.
    /// </summary>
    public bool GoldenSignBias { get; init; }

    /// <summary>As <see cref="GoldenSignBias"/>, for ALTREF: a later picture's hidden frame.</summary>
    public bool AltRefSignBias { get; init; }

    /// <summary>False: what this frame's symbols change in the probabilities is its own; the next frame starts from those before it.</summary>
    public bool KeepProbabilities { get; init; } = true;

    /// <summary>
    /// Which of the four saved sets of probabilities (0 .. 3) the frame starts from and leaves its own in: frames of different kinds need not spoil each other's. A key frame sets
    /// all four to the defaults. Intra-only and error resilient frames have set 0, whatever is asked here; see <see cref="ResetContexts"/>.
    /// </summary>
    public int Context
    {
        get => _context;
        init => _context = value is >= 0 and <= 3 ? value : throw new ArgumentOutOfRangeException(nameof(value), "There are four saved contexts, 0 .. 3.");
    }
    private readonly int _context;

    /// <summary>
    /// Every block is an intra block, as in a key frame, but the references it does not become stay as they are. Only for hidden frames (<see cref="Show"/> false), by the standard:
    /// <see cref="Vp9EncoderGpu.ShowReference"/> shows it. With 4:2:0 and 8 bits it names no colour space: from here to the next key frame decoders take the pictures for BT.601 in the
    /// studio range, as the standard says, so it is refused for others.
    /// </summary>
    public bool IntraOnly { get; init; }

    /// <summary>
    /// Intra-only frames: which saved probabilities go back to the defaults before the frame starts from set 0: none, that of <see cref="Context"/>, or all four. ffmpeg's own VP9
    /// decoder (8.1) shows other pictures than libvpx, the reference decoder, after a frame that resets one set with a <see cref="Context"/> other than 0: use 0 or all four where it
    /// may be the player's.
    /// </summary>
    public Vp9ContextReset ResetContexts { get; init; }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.

namespace SpawnDev.Codecs.Video.Vp9;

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

/// <summary>What an inter frame does besides showing its picture (<see cref="Vp9EncoderGpu.Frame"/>). A key frame is always shown and becomes every reference.</summary>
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
}

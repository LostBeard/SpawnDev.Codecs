// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>How the GPU that will show the texture computes the colours between a BC1 block's two ends. The specification leaves the last digits open.</summary>
public enum BcnInterpolation
{
    /// <summary>Exactly, cut to 8 bits: as <see cref="BcnDecoderGpu"/> and most software decoders. A good choice if nothing is known about the GPU.</summary>
    Exact = 0,
    /// <summary>As NVIDIA's GPUs do.</summary>
    Nvidia = 1,
    /// <summary>As AMD's GPUs do.</summary>
    Amd = 2,
    /// <summary>Exactly, rounded to the nearest: as Microsoft's reference rasterizer.</summary>
    Rounded = 3,
}

/// <summary>The two kinds of one-channel blocks (BC4, BC5's two, BC3's alpha) that an encoder may choose from.</summary>
[Flags]
public enum BcnChannelModes
{
    /// <summary>Eight values, evenly from one end to the other.</summary>
    EightValues = 1,
    /// <summary>Six values between the ends, and the least and the greatest there are.</summary>
    SixValues = 2,
    /// <summary>Whichever is better for the block.</summary>
    Both = EightValues | SixValues,
}

/// <summary>
/// Settings for BC1 to BC5 blocks of higher quality. The blocks are the ones that rgbcx writes (the encoder of bc7enc_rdo and Basis Universal). Without options
/// <see cref="BcnEncoderGpu"/> writes those of etcpak: a single quick look at each block.
/// </summary>
public sealed record BcnEncodeOptions
{
    /// <summary>The highest <see cref="Level"/>.</summary>
    public const int MaxLevel = 18;

    /// <summary>
    /// How much is tried for a colour block (BC1, and the colour of BC2 and BC3), 0 to 18. 0 to 4 improve the ends once or twice; from 5 on BC1 may use blocks of three colours; from 6
    /// on trained orderings of the pixels are tried, more with each level; from 13 on also a second start and a search among the neighbours of the ends found.
    /// </summary>
    public int Level { get; init; } = 10;

    /// <summary>BC1, level 5 and up: blocks may have three colours (the two ends and the one half way) where that is better. BC2 and BC3 have no such blocks.</summary>
    public bool ThreeColors { get; init; } = true;

    /// <summary>
    /// BC1, level 5 and up: black pixels may become transparent black, which leaves the block's colours to the others. Only for textures whose alpha nobody reads. Not with
    /// <see cref="BcnFormat.Bc1Alpha"/>, whose alpha means something.
    /// </summary>
    public bool TransparentBlack { get; init; }

    /// <summary>What the colours between a BC1 block's ends will look like. BC2's and BC3's colours are the same blocks.</summary>
    public BcnInterpolation Interpolation { get; init; }

    /// <summary>
    /// One-channel blocks (BC4, BC5, BC3's alpha): how far the search for the best ends goes to either side of the block's least and greatest value, 0 to 255. The work grows with its
    /// square. -1: no search, the least and the greatest value and eight steps.
    /// </summary>
    public int ChannelRadius { get; init; } = 3;

    /// <summary>One-channel blocks: the kinds to choose from. Some old GPUs need one kind; a <see cref="ChannelRadius"/> of -1 has only eight values.</summary>
    public BcnChannelModes ChannelModes { get; init; } = BcnChannelModes.Both;

    internal void Validate(BcnFormat format)
    {
        if (format is BcnFormat.Bc7 or BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned) throw new ArgumentException($"{nameof(BcnEncodeOptions)} are for BC1 to BC5, {nameof(Bc7EncodeOptions)} for BC7.", nameof(format));
        if (Level is < 0 or > MaxLevel) throw new ArgumentOutOfRangeException(nameof(Level), "0 to 18");
        if (!Enum.IsDefined(Interpolation)) throw new ArgumentOutOfRangeException(nameof(Interpolation));
        if (ChannelRadius is < -1 or > 255) throw new ArgumentOutOfRangeException(nameof(ChannelRadius), "-1 to 255");
        if ((ChannelModes & BcnChannelModes.Both) == 0 || (ChannelModes & ~BcnChannelModes.Both) != 0) throw new ArgumentOutOfRangeException(nameof(ChannelModes));
        if (TransparentBlack && format == BcnFormat.Bc1Alpha) throw new ArgumentException("Black pixels cannot become transparent where the alpha means something.", nameof(TransparentBlack));
    }
}

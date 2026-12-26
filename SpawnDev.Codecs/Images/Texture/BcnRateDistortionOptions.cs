// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>
/// Settings of <see cref="BcnRateDistortionGpu"/>: all of bc7enc_rdo's. The blocks are the ones that it writes with them. For BC1 the last three have to be those that the blocks were
/// encoded with (<see cref="For"/> takes them over).
/// </summary>
public sealed record BcnRateDistortionOptions
{
    /// <summary>
    /// What a bit saved is worth, 1/1000 to 1000: a block changes if its mean squared error (more of it in smooth blocks) grows by less than this for each bit. Higher makes files smaller
    /// and pictures worse; 0.1 to 4 are common. The same value costs BC7 far more than BC1 (on a film frame, 2 took 0.9 dB from BC1 and 8.9 dB from BC7), so begin lower for BC7.
    /// </summary>
    public float Lambda { get; init; } = 1;

    /// <summary>How many bytes back a block looks for runs to take over, 1 to 65536. More finds better runs and takes longer in proportion.</summary>
    public int LookBackBytes { get; init; } = 128;

    /// <summary>A block may take over two runs. Smaller files for up to twice the time.</summary>
    public bool TwoRuns { get; init; } = true;

    /// <summary>A run may have another place in the block than where it comes from. Many times slower, for a small gain.</summary>
    public bool MovedRuns { get; init; }

    /// <summary>Look for large areas without any detail (skies, walls), where errors are seen most easily, and keep them nearly as they are. BC4 and BC5 have no such search.</summary>
    public bool ProtectFlatAreas { get; init; } = true;

    /// <summary>What the error of a block without any detail is multiplied by, 0 to 1000000; the more detail, the nearer to 1. Null: a value that goes with <see cref="Lambda"/>, 10 to 50.</summary>
    public float? SmoothBlockScale { get; init; }

    /// <summary>The standard deviation of a channel from which a block counts as detailed, 1/1000 to 1000.</summary>
    public float SmoothBlockDeviation { get; init; } = 18;

    /// <summary>A block's error (root mean square; at least 1) may grow to this many times itself, 1/1000 to 1000.</summary>
    public float MostErrorGrowth { get; init; } = 10;

    /// <summary>Blocks that show their pixels exactly stay as they are.</summary>
    public bool KeepExactBlocks { get; init; }

    /// <summary>What an error in red, green, blue and (BC7) alpha counts, 0 to 4096, together at most 4096. One-channel blocks have only one.</summary>
    public (int Red, int Green, int Blue, int Alpha) Weights { get; init; } = (1, 1, 1, 1);

    /// <summary>
    /// The picture is done in parts of so many blocks, side by side; the first blocks of a part find nothing to take over. bc7enc_rdo cuts pictures of 4096 blocks and more into 128
    /// parts. With 512, files are about 0.1 % larger than with a single part (<see cref="int.MaxValue"/>), which takes many times longer.
    /// </summary>
    public int BlocksPerPart { get; init; } = 512;

    /// <summary>BC1: the blocks may have three colours, see <see cref="BcnEncodeOptions.ThreeColors"/>.</summary>
    public bool ThreeColors { get; init; } = true;

    /// <summary>BC1: black pixels may be transparent, see <see cref="BcnEncodeOptions.TransparentBlack"/>.</summary>
    public bool TransparentBlack { get; init; }

    /// <summary>What the colours between a block's ends will look like, see <see cref="BcnEncodeOptions.Interpolation"/>.</summary>
    public BcnInterpolation Interpolation { get; init; }

    /// <summary>Settings for BC1 to BC5 blocks that were encoded with <paramref name="options"/>.</summary>
    public static BcnRateDistortionOptions For(BcnEncodeOptions options, float lambda = 1)
    {
        ArgumentNullException.ThrowIfNull(options);
        return new() { Lambda = lambda, ThreeColors = options.ThreeColors, TransparentBlack = options.TransparentBlack, Interpolation = options.Interpolation };
    }

    internal void Validate(BcnFormat format)
    {
        if (!Enum.IsDefined(format)) throw new ArgumentOutOfRangeException(nameof(format));
        if (format is BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned) throw new ArgumentException("BC6H blocks have no rate-distortion pass.", nameof(format));
        foreach (var (value, name) in new[] { (Lambda, nameof(Lambda)), (SmoothBlockDeviation, nameof(SmoothBlockDeviation)), (MostErrorGrowth, nameof(MostErrorGrowth)) })
            if (!(value >= 0.001f && value <= 1000)) throw new ArgumentOutOfRangeException(name, "1/1000 to 1000");
        if (SmoothBlockScale is { } scale && !(scale >= 0 && scale <= 1000000)) throw new ArgumentOutOfRangeException(nameof(SmoothBlockScale), "0 to 1000000");
        if (LookBackBytes is < 1 or > 65536) throw new ArgumentOutOfRangeException(nameof(LookBackBytes), "1 to 65536");
        if (BlocksPerPart < 1) throw new ArgumentOutOfRangeException(nameof(BlocksPerPart), "1 or more");
        if (!Enum.IsDefined(Interpolation)) throw new ArgumentOutOfRangeException(nameof(Interpolation));
        var (red, green, blue, alpha) = Weights;
        long colors = (long)red + green + blue;
        if (red < 0 || green < 0 || blue < 0 || alpha < 0 || colors + alpha > 4096 || (format == BcnFormat.Bc7 ? colors + alpha : colors) == 0)
            throw new ArgumentOutOfRangeException(nameof(Weights), "not negative, together 1 to 4096");
        if (TransparentBlack && format == BcnFormat.Bc1Alpha) throw new ArgumentException("Black pixels cannot become transparent where the alpha means something.", nameof(TransparentBlack));
    }
}

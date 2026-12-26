// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The kinds of BC7 blocks. <see cref="Bc7EncodeOptions"/> chooses from modes 1, 5, 6 and 7, <see cref="Bc7AllModesEncodeOptions"/> from all.</summary>
[Flags]
public enum Bc7Modes
{
    /// <summary>Three pairs of coarse colours for one of 16 partitions of the block, 8 steps between them: blocks without alpha only.</summary>
    Mode0 = 1 << 0,
    /// <summary>Two pairs of colours for one of 64 partitions of the block, 8 steps between them: blocks without alpha only.</summary>
    Mode1 = 1 << 1,
    /// <summary>Three pairs of colours for one of 64 partitions, 4 steps between them: blocks without alpha only.</summary>
    Mode2 = 1 << 2,
    /// <summary>Two pairs of fine colours for one of 64 partitions, 4 steps between them: blocks without alpha only.</summary>
    Mode3 = 1 << 3,
    /// <summary>One pair of coarse colours, and one channel with indices of its own: 4 steps for one of them, 8 for the other.</summary>
    Mode4 = 1 << 4,
    /// <summary>One pair of colours, and one channel (mostly alpha) with indices of its own, 4 steps each.</summary>
    Mode5 = 1 << 5,
    /// <summary>One pair of colours with alpha, 16 steps between them.</summary>
    Mode6 = 1 << 6,
    /// <summary>Two pairs of colours with alpha for one of 64 partitions, 4 steps between them: blocks with alpha only.</summary>
    Mode7 = 1 << 7,
    /// <summary>All of them.</summary>
    All = Mode0 | Mode1 | Mode2 | Mode3 | Mode4 | Mode5 | Mode6 | Mode7,
}

/// <summary>
/// Settings for BC7 blocks: all of bc7enc's. The blocks are the ones that bc7enc writes with them; the defaults are its defaults, and what <see cref="BcnEncoderGpu"/> writes without
/// options. <see cref="Bc7AllModesEncodeOptions"/> tries all eight modes.
/// </summary>
public sealed record Bc7EncodeOptions
{
    /// <summary>0 to 4: how many variations of each block's indices are tried. A level costs up to twice the time of the one below.</summary>
    public int UberLevel { get; init; }

    private const Bc7Modes Known = Bc7Modes.Mode1 | Bc7Modes.Mode5 | Bc7Modes.Mode6 | Bc7Modes.Mode7;

    /// <summary>
    /// The kinds of blocks to choose from: modes 1, 5 (blocks with alpha only), 6 and 7. Together they have to cover blocks with and without alpha, unless <see cref="ForceAlpha"/> is set.
    /// </summary>
    public Bc7Modes Modes { get; init; } = Known;

    /// <summary>How many of the 64 partitions are judged, the most used ones first, 0 to 64. 0 leaves out <see cref="Bc7Modes.Mode1"/>.</summary>
    public int MaxPartitions { get; init; } = 64;

    /// <summary>
    /// Errors are measured in luma and chroma, for pictures people look at; off: in red, green and blue, for data such as normal maps. Set <see cref="Weights"/> to go with it, or use
    /// <see cref="Linear"/>.
    /// </summary>
    public bool Perceptual { get; init; } = true;

    /// <summary>
    /// What an error counts: luma, red chroma, blue chroma and alpha, or red, green, blue and alpha. Up to 512 each always work; larger ones as long as the greatest error of a pixel
    /// stays below 2^31.
    /// </summary>
    public (int First, int Second, int Third, int Alpha) Weights { get; init; } = (128, 64, 16, 32);

    /// <summary>Improve the ends of each block by least squares.</summary>
    public bool LeastSquares { get; init; } = true;

    /// <summary>Skip partitions that the most used ones make unlikely: a little faster, and hardly worse.</summary>
    public bool FilterPartitions { get; init; } = true;

    /// <summary>Code all blocks as blocks with alpha.</summary>
    public bool ForceAlpha { get; init; }

    /// <summary>Mode 6 takes its ends from fewer values, so that the blocks compress better afterwards.</summary>
    public bool FewerMode6Ends { get; init; }

    /// <summary>Mode 1's shared last bit is 0 unless the block is nearly white, so that the blocks compress better afterwards.</summary>
    public bool PlainMode1LastBits { get; init; }

    /// <summary>What the error counts with a last bit of 1 (1/1024 to 1024). Above 1 the bit is 0 more often, which compresses better.</summary>
    public float LastBitWeight { get; init; } = 1;

    /// <summary>What a mode's error counts when the best one is chosen (1/1024 to 1024): below 1 prefers the mode.</summary>
    public float Mode1Weight { get; init; } = 1;
    /// <inheritdoc cref="Mode1Weight"/>
    public float Mode5Weight { get; init; } = 1;
    /// <inheritdoc cref="Mode1Weight"/>
    public float Mode6Weight { get; init; } = 1;
    /// <inheritdoc cref="Mode1Weight"/>
    public float Mode7Weight { get; init; } = 1;

    /// <summary>What the error of the first 16 partitions counts (1/1024 to 1024), the ones with simple shapes: slightly below 1 prefers them.</summary>
    public float SimplePartitionWeight { get; init; } = 1;

    /// <summary>For data: errors in red, green, blue and alpha that all count the same.</summary>
    public static Bc7EncodeOptions Linear { get; } = new() { Perceptual = false, Weights = (1, 1, 1, 1) };

    /// <summary>The weights as the errors are multiplied with them: bc7enc_compress_block scales those of luma and chroma for YCbCr as BT.709 has it.</summary>
    internal (double First, double Second, double Third, double Alpha) ScaledWeights()
    {
        if (!Perceptual) return Weights;
        const float red = (.5f / (1.0f - .2126f)) * (.5f / (1.0f - .2126f)), blue = (.5f / (1.0f - .0722f)) * (.5f / (1.0f - .0722f));
        return (Math.Truncate(Weights.First * 4.0f), Math.Truncate((float)(Weights.Second * 4.0f * red)), Math.Truncate((float)(Weights.Third * 4.0f * blue)), Weights.Alpha * 4.0);
    }

    internal void Validate()
    {
        if (UberLevel is < 0 or > 4) throw new ArgumentOutOfRangeException(nameof(UberLevel), "0 to 4");
        if (MaxPartitions is < 0 or > 64) throw new ArgumentOutOfRangeException(nameof(MaxPartitions), "0 to 64");
        if ((Modes & ~Known) != 0) throw new ArgumentOutOfRangeException(nameof(Modes), "modes 1, 5, 6 and 7");
        bool alpha = (Modes & ~Bc7Modes.Mode1) != 0, opaque = Modes.HasFlag(Bc7Modes.Mode6) || (Modes.HasFlag(Bc7Modes.Mode1) && MaxPartitions > 0);
        if (!alpha || !(opaque || ForceAlpha)) throw new ArgumentException("No mode is left for some blocks: those with alpha need mode 5, 6 or 7, the others mode 1 (with partitions) or 6.", nameof(Modes));
        var (first, second, third, fourth) = ScaledWeights();
        // the greatest difference of two colours in luma, the chromas and alpha (see Bc7EncoderGpu.PutColour), or 255 each
        double most = Perceptual ? first * 510.0 * 510 + second * 803.0 * 803 + third * 947.0 * 947 + fourth * 255.0 * 255 : (first + second + third + fourth) * 255.0 * 255;
        if (first < 0 || second < 0 || third < 0 || fourth < 0 || most >= int.MaxValue) throw new ArgumentOutOfRangeException(nameof(Weights), "not negative, and the greatest error of a pixel below 2^31");
        foreach (var (value, name) in new[] { (LastBitWeight, nameof(LastBitWeight)), (Mode1Weight, nameof(Mode1Weight)), (Mode5Weight, nameof(Mode5Weight)), (Mode6Weight, nameof(Mode6Weight)),
            (Mode7Weight, nameof(Mode7Weight)), (SimplePartitionWeight, nameof(SimplePartitionWeight)) })
            if (!(value >= 1f / 1024 && value <= 1024)) throw new ArgumentOutOfRangeException(name, "1/1024 to 1024");
    }
}

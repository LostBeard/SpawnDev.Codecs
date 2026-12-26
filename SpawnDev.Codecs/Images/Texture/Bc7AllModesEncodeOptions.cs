// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>bc7e's presets for <see cref="Bc7AllModesEncodeOptions.ForPreset"/>, from the fastest to the best.</summary>
public enum Bc7EncodePreset
{
    /// <summary>Mode 6 for blocks without alpha, and few tries for the others.</summary>
    UltraFast,
    /// <summary>The modes that help most, one try each.</summary>
    VeryFast,
    /// <summary>As <see cref="VeryFast"/>; with errors in red, green and blue a second partition instead of mode 0.</summary>
    Fast,
    /// <summary>The first uber level.</summary>
    Basic,
    /// <summary>All eight modes, and every choice of the last bits.</summary>
    Slow,
    /// <summary>Two partitions for each mode, and uber level 2.</summary>
    VerySlow,
    /// <summary>Four partitions for each mode, and uber level 4.</summary>
    Slowest,
}

/// <summary>The channels that may have indices of their own in a block of mode 4 or 5.</summary>
[Flags]
public enum Bc7Channels
{
    /// <summary>None of the colours: alpha has its own indices.</summary>
    Alpha = 1,
    /// <summary>Red; alpha shares the indices of green and blue.</summary>
    Red = 2,
    /// <summary>Green; alpha shares the indices of red and blue.</summary>
    Green = 4,
    /// <summary>Blue; alpha shares the indices of red and green.</summary>
    Blue = 8,
    /// <summary>Each of them is tried.</summary>
    All = Alpha | Red | Green | Blue,
}

/// <summary>Which indices of a mode 4 block have three bits; the others have two.</summary>
[Flags]
public enum Bc7Mode4Indices
{
    /// <summary>Those of the channel that has its own.</summary>
    FineChannel = 1,
    /// <summary>Those of the other three channels.</summary>
    FineColours = 2,
    /// <summary>Both are tried.</summary>
    Both = FineChannel | FineColours,
}

/// <summary>How the first uber level varies the best indices found.</summary>
[Flags]
public enum Bc7Variations
{
    /// <summary>The pixels at the low end move one step up.</summary>
    LowEnd = 1,
    /// <summary>The pixels at the high end move one step down.</summary>
    HighEnd = 2,
    /// <summary>Both move.</summary>
    BothEnds = 4,
    /// <summary>Each of the three is tried.</summary>
    All = LowEnd | HighEnd | BothEnds,
}

/// <summary>
/// Settings for BC7 blocks of all eight modes: all of bc7e's. The blocks are the ones that bc7e writes with them. <see cref="ForPreset"/> gives its presets; the defaults are its preset
/// "slow". <see cref="Bc7EncodeOptions"/> knows fewer modes, but more ways to make blocks that compress well.
/// </summary>
public sealed record Bc7AllModesEncodeOptions
{
    /// <summary>The modes for blocks without alpha: 0 to 6. Modes 4 and 5 are tried only when errors are measured in red, green and blue (<see cref="Perceptual"/> off).</summary>
    public Bc7Modes OpaqueModes { get; init; } = Bc7Modes.Mode0 | Bc7Modes.Mode1 | Bc7Modes.Mode2 | Bc7Modes.Mode3 | Bc7Modes.Mode4 | Bc7Modes.Mode5 | Bc7Modes.Mode6;

    /// <summary>The modes for blocks with alpha: 4 to 7.</summary>
    public Bc7Modes AlphaModes { get; init; } = Bc7Modes.Mode4 | Bc7Modes.Mode5 | Bc7Modes.Mode6 | Bc7Modes.Mode7;

    /// <summary>
    /// How many partitions of each block are tried, 1 to 64 (mode 0: 1 to 16). The likeliest ones are chosen by a quick estimate. Modes 1 and 3 share theirs.
    /// </summary>
    public (int Mode0, int Modes1And3, int Mode2, int Mode7) Tries { get; init; } = (1, 1, 1, 2);

    /// <summary>How many partitions there are to choose from, 1 to 64 (mode 0: 1 to 16): the first ones have the simplest shapes.</summary>
    public (int Mode0, int Modes1And3, int Mode2, int Mode7) Partitions { get; init; } = (16, 64, 64, 64);

    /// <summary>0 to 4: how many variations of each block's indices are tried.</summary>
    public int UberLevel { get; init; }

    /// <summary>The variations of uber level 1 and above.</summary>
    public Bc7Variations Variations { get; init; } = Bc7Variations.All;

    /// <summary>0 to 8: how often the ends of each block are improved by least squares.</summary>
    public int LeastSquaresPasses { get; init; } = 1;

    /// <summary>Try every choice of the last bits that the colours of an end share; off: take those that come nearest to the ends.</summary>
    public bool SearchLastBits { get; init; } = true;

    /// <summary>
    /// Errors are measured in luma and chroma, for pictures people look at; off: in red, green and blue, for data such as normal maps. Set <see cref="Weights"/> to go with it, or use
    /// <see cref="ForPreset"/>.
    /// </summary>
    public bool Perceptual { get; init; } = true;

    /// <summary>What an error counts: luma, red chroma, blue chroma and alpha, or red, green, blue and alpha. Together, times <see cref="AlphaWeightFactors"/>, at most 4096.</summary>
    public (int First, int Second, int Third, int Alpha) Weights { get; init; } = (128, 64, 16, 256);

    /// <summary>What the <see cref="Weights"/> are multiplied with for modes 6 and 7 in blocks with alpha.</summary>
    public (int First, int Second, int Third, int Alpha) AlphaWeightFactors { get; init; } = (1, 1, 1, 1);

    /// <summary>The channels that get indices of their own in mode 4, one after the other.</summary>
    public Bc7Channels Mode4Channels { get; init; } = Bc7Channels.All;

    /// <summary>The same for mode 5.</summary>
    public Bc7Channels Mode5Channels { get; init; } = Bc7Channels.All;

    /// <summary>Which of its indices are the finer ones in mode 4.</summary>
    public Bc7Mode4Indices Mode4Indices { get; init; } = Bc7Mode4Indices.Both;

    /// <summary>
    /// In blocks with alpha too red, green or blue may have their own indices in mode 4 (as <see cref="Mode4Channels"/> says); off: only alpha. Never when errors are measured in luma and
    /// chroma.
    /// </summary>
    public bool Mode4ColoursWithAlpha { get; init; } = true;

    /// <summary>The same for mode 5.</summary>
    public bool Mode5ColoursWithAlpha { get; init; } = true;

    /// <summary>One of bc7e's presets, for pictures (<paramref name="perceptual"/>: errors in luma and chroma) or for data (errors in red, green, blue and alpha that count the same).</summary>
    public static Bc7AllModesEncodeOptions ForPreset(Bc7EncodePreset preset, bool perceptual = true)
    {
        var slow = new Bc7AllModesEncodeOptions();
        if (!perceptual) slow = slow with { Perceptual = false, Weights = (1, 1, 1, 1) };
        var quick = slow with { SearchLastBits = false, Tries = (1, 1, 1, 1), AlphaModes = Bc7Modes.Mode4 | Bc7Modes.Mode6 | Bc7Modes.Mode7 };
        const Bc7Modes few = Bc7Modes.Mode1 | Bc7Modes.Mode6;
        return preset switch
        {
            Bc7EncodePreset.UltraFast => quick with
            {
                OpaqueModes = Bc7Modes.Mode6, AlphaModes = Bc7Modes.Mode4 | Bc7Modes.Mode5 | Bc7Modes.Mode6, Mode4Channels = Bc7Channels.Alpha | Bc7Channels.Green, Mode5Channels = Bc7Channels.Alpha,
            },
            Bc7EncodePreset.VeryFast => quick with { OpaqueModes = perceptual ? few : few | Bc7Modes.Mode0 | Bc7Modes.Mode3 },
            Bc7EncodePreset.Fast => quick with { OpaqueModes = perceptual ? few : few | Bc7Modes.Mode3, Tries = (1, perceptual ? 1 : 2, 1, 1) },
            Bc7EncodePreset.Basic => quick with
            {
                OpaqueModes = perceptual ? few : few | Bc7Modes.Mode0 | Bc7Modes.Mode3 | Bc7Modes.Mode4 | Bc7Modes.Mode5, AlphaModes = slow.AlphaModes, UberLevel = 1,
                Partitions = perceptual ? slow.Partitions : (16, 32, 32, 32),
            },
            Bc7EncodePreset.Slow => slow,
            Bc7EncodePreset.VerySlow => slow with { UberLevel = 2, Tries = (2, 2, 2, 2) },
            Bc7EncodePreset.Slowest => slow with { UberLevel = 4, Tries = (4, 4, 4, 4) },
            _ => throw new ArgumentOutOfRangeException(nameof(preset)),
        };
    }

    /// <summary>The channels that mode 4 or 5 tries for blocks with alpha.</summary>
    internal Bc7Channels ChannelsWithAlpha(bool mode4)
        => (mode4 ? Mode4Channels : Mode5Channels) & (!Perceptual && (mode4 ? Mode4ColoursWithAlpha : Mode5ColoursWithAlpha) ? Bc7Channels.All : Bc7Channels.Alpha);

    internal void Validate()
    {
        static bool within((int A, int B, int C, int D) v, int first) => v.A >= 1 && v.A <= first && v.B is >= 1 and <= 64 && v.C is >= 1 and <= 64 && v.D is >= 1 and <= 64;
        if (UberLevel is < 0 or > 4) throw new ArgumentOutOfRangeException(nameof(UberLevel), "0 to 4");
        if (LeastSquaresPasses is < 0 or > 8) throw new ArgumentOutOfRangeException(nameof(LeastSquaresPasses), "0 to 8");
        if (!within(Tries, 16)) throw new ArgumentOutOfRangeException(nameof(Tries), "1 to 64, mode 0: 1 to 16");
        if (!within(Partitions, 16)) throw new ArgumentOutOfRangeException(nameof(Partitions), "1 to 64, mode 0: 1 to 16");
        if ((Variations & ~Bc7Variations.All) != 0) throw new ArgumentOutOfRangeException(nameof(Variations));
        if ((Mode4Channels & ~Bc7Channels.All) != 0) throw new ArgumentOutOfRangeException(nameof(Mode4Channels));
        if ((Mode5Channels & ~Bc7Channels.All) != 0) throw new ArgumentOutOfRangeException(nameof(Mode5Channels));
        if ((Mode4Indices & ~Bc7Mode4Indices.Both) != 0) throw new ArgumentOutOfRangeException(nameof(Mode4Indices));
        const Bc7Modes always = Bc7Modes.Mode6 | Bc7Modes.Mode7, separate = Bc7Modes.Mode4 | Bc7Modes.Mode5;
        if ((OpaqueModes & ~(Bc7Modes.All ^ Bc7Modes.Mode7)) != 0) throw new ArgumentOutOfRangeException(nameof(OpaqueModes), "modes 0 to 6");
        if ((AlphaModes & ~(always | separate)) != 0) throw new ArgumentOutOfRangeException(nameof(AlphaModes), "modes 4 to 7");
        bool four = Mode4Indices != 0;
        bool opaque = (OpaqueModes & ~separate) != 0
            || (!Perceptual && ((four && OpaqueModes.HasFlag(Bc7Modes.Mode4) && Mode4Channels != 0) || (OpaqueModes.HasFlag(Bc7Modes.Mode5) && Mode5Channels != 0)));
        bool alpha = (AlphaModes & always) != 0 || (four && AlphaModes.HasFlag(Bc7Modes.Mode4) && ChannelsWithAlpha(true) != 0) || (AlphaModes.HasFlag(Bc7Modes.Mode5) && ChannelsWithAlpha(false) != 0);
        if (!opaque) throw new ArgumentException("No mode is left for blocks without alpha.", nameof(OpaqueModes));
        if (!alpha) throw new ArgumentException("No mode is left for blocks with alpha.", nameof(AlphaModes));
        long plain = 0, multiplied = 0;
        foreach (var (weight, factor) in new[] { (Weights.First, AlphaWeightFactors.First), (Weights.Second, AlphaWeightFactors.Second), (Weights.Third, AlphaWeightFactors.Third), (Weights.Alpha, AlphaWeightFactors.Alpha) })
        {
            if (weight < 0) throw new ArgumentOutOfRangeException(nameof(Weights), "not negative");
            if (factor < 0) throw new ArgumentOutOfRangeException(nameof(AlphaWeightFactors), "not negative");
            plain += weight;
            multiplied += (long)weight * factor;
        }
        if (plain > 4096) throw new ArgumentOutOfRangeException(nameof(Weights), "together at most 4096");
        if (multiplied > 4096) throw new ArgumentOutOfRangeException(nameof(AlphaWeightFactors), "the weights times these together at most 4096");
    }
}

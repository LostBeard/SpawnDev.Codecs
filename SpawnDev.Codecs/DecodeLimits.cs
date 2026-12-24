// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).

namespace SpawnDev.Codecs;

/// <summary>
/// How large what a decoder makes of a file may be. A file of a few hundred bytes can stand for a picture of many gigabytes, and most formats allow that: without a limit, whoever sends a file
/// decides how much memory is taken. Every decoder has a property <c>Limits</c> with <see cref="Default"/> in it.
/// </summary>
/// <remarks>
/// A file above a limit is a <see cref="DecodeLimitException"/>, thrown before memory is taken for what it claims. Files that claim more than their own data can hold are refused as damaged whatever
/// the limits are, also with <see cref="None"/>.
/// </remarks>
public sealed record DecodeLimits
{
    /// <summary>What sound decoders give at most by themselves: the samples one array can hold, 8 GB.</summary>
    internal const long OneFloatArray = 4L * 0x7FFFFFC7;

    /// <summary>268,435,456 pixels (16384 x 16384) a picture or frame, and each decoder's own bound for the output.</summary>
    public static DecodeLimits Default { get; } = new();

    /// <summary>No bounds but those of the formats and of the decoders' own 32-bit numbers.</summary>
    public static DecodeLimits None { get; } = new() { MaxPixels = long.MaxValue, MaxOutputBytes = long.MaxValue };

    /// <summary>The most pixels of a picture, and of each frame, tile and canvas of an animation or a film.</summary>
    public long MaxPixels { get; init; } = 1L << 28;

    /// <summary>
    /// The most bytes one call gives. Null, the default, is each decoder's own bound: 2 GB for archives and compressed data, 8 GB for sound (what one array of floats holds), and none for the frames of
    /// a film together, of which each is within <see cref="MaxPixels"/>. A number set here counts for all of them, for a film over all its frames together.
    /// </summary>
    public long? MaxOutputBytes { get; init; }

    /// <summary>Refuse a picture that is too large.</summary>
    /// <param name="what">What it is, for the message: "PNG picture".</param>
    /// <param name="width">Its size, as the file says it.</param>
    /// <param name="height">See <paramref name="width"/>.</param>
    internal void CheckPixels(string what, long width, long height)
    {
        // (not the product: that of two claimed numbers may pass 2^63)
        if (width > 0 && height > MaxPixels / width)
            throw new DecodeLimitException($"{what}: {width} x {height} pixels are more than the {MaxPixels} that {nameof(DecodeLimits)}.{nameof(MaxPixels)} allows.");
    }

    /// <summary>Refuse an output that is too large.</summary>
    /// <param name="what">What it is, for the message.</param>
    /// <param name="bytes">Its size.</param>
    /// <param name="own">The decoder's own bound, which counts unless <see cref="MaxOutputBytes"/> is set.</param>
    internal void CheckOutput(string what, long bytes, long own = int.MaxValue)
    {
        if (bytes > (MaxOutputBytes ?? own))
            throw new DecodeLimitException($"{what}: {bytes} bytes are more than the {MaxOutputBytes ?? own} that {nameof(DecodeLimits)}.{nameof(MaxOutputBytes)} allows{(MaxOutputBytes == null ? " by default" : "")}.");
    }
}

/// <summary>
/// A file is larger than the decoder may make it (<see cref="DecodeLimits"/>, or an option such as <see cref="Compression.DeflateDecodeOptions.MaxOutputBytes"/>). It is not damaged: with a higher limit
/// it can be decoded, if the memory is there. The message names the file's number, the limit, and the property to set.
/// </summary>
public sealed class DecodeLimitException : Exception
{
    /// <summary>A file above a limit.</summary>
    public DecodeLimitException(string message) : base(message) { }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The order of an AV1 stream with hidden frames (Plans/PLAN-Encoders-Full-Coverage.md, M11): a group's last picture is coded first, then, as far as there are levels, the one in the
// middle of what is left before the nearest that waits, and so on. With three levels eight pictures are coded as 8 4 2 1 (2) 3 (4) 6 5 (6) 7 (8), where a number in brackets shows a
// frame that is there already.

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>Which pictures are coded ahead of their turn, and at which quantizer.</summary>
internal static class Av1FramesAhead
{
    /// <summary>The picture to be coded ahead next, before <paramref name="k"/>, the next to be shown; -1: none.</summary>
    /// <param name="waiting">Those that are coded and not shown yet, the nearest last.</param>
    /// <param name="k">The next picture to be shown.</param>
    /// <param name="levels">How many can wait at once.</param>
    /// <param name="last">The last picture of a group that begins with <paramref name="k"/>, for when none is waiting.</param>
    public static int Next(IReadOnlyList<int> waiting, int k, int levels, int last)
    {
        if (waiting.Count >= levels) return -1;
        int next = waiting.Count == 0 ? last : (k - 1 + waiting[^1]) / 2;
        return next > k ? next : -1;   // the next one itself is coded when it is its turn
    }

    /// <summary>
    /// The temporal layer of the frame <paramref name="after"/> frames after one of layer 0 that takes every reference, of <paramref name="layers"/>: every other frame is of the highest, every
    /// other one of the rest of the next, and so on (with three: 0 2 1 2).
    /// </summary>
    public static int TemporalLayer(int after, int layers)
    {
        int within = after & ((1 << (layers - 1)) - 1);
        return within == 0 ? 0 : layers - 1 - System.Numerics.BitOperations.TrailingZeroCount(within);
    }

    /// <summary>
    /// The quantizer index whose step is <paramref name="ratio"/> times that of <paramref name="index"/>, or the next coarser one there is; <paramref name="steps"/>: every index's step.
    /// Index 0 is lossless: it stays, and no other becomes it.
    /// </summary>
    public static int AtRatio(IReadOnlyList<double> steps, int index, double ratio)
    {
        if (index == 0 | ratio == 1) return index;
        double wanted = steps[index] * ratio;
        int at = index;
        while (at > 1 && steps[at] > wanted) at--;
        while (at < steps.Count - 1 && steps[at] < wanted) at++;
        return at;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder: what a frame header can say besides a picture's quantizer, as options of the encoder.

using System.Linq;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The AV1 loop filter's options besides its levels, which the encoder chooses for each frame.</summary>
public sealed class Av1FilterOptions
{
    /// <summary>0 (the default) .. 7: the higher, the more of the detail next to an edge stays as it is.</summary>
    public int Sharpness { get; init; }

    /// <summary>
    /// What is added to the level of intra blocks, and of those that predict from LAST, LAST2, LAST3, GOLDEN, BWDREF, ALTREF2 and ALTREF: eight values, -63 .. 63 (doubled from level 32 on;
    /// libaom: 1, 0, 0, 0, -1, 0, -1, -1). This encoder's blocks predict from LAST, the frame before, GOLDEN, an older one, and ALTREF, one that was coded ahead. Null: nothing.
    /// </summary>
    public int[]? ReferenceDeltas { get; init; }

    /// <summary>What is added to the level of inter blocks coded with the frame's own motion (none), and of the other inter blocks: two values, -63 .. 63. Null: nothing.</summary>
    public int[]? ModeDeltas { get; init; }

    internal bool HasDeltas => (ReferenceDeltas ?? ModeDeltas) != null;

    /// <summary>The ten deltas as a frame has them: eight by reference, two by mode.</summary>
    internal int[] Deltas => (ReferenceDeltas ?? new int[8]).Concat(ModeDeltas ?? new int[2]).ToArray();

    internal void Check()
    {
        if (Sharpness is < 0 or > 7) throw new ArgumentOutOfRangeException(nameof(Sharpness), "The AV1 loop filter's sharpness is 0 .. 7.");
        if (ReferenceDeltas is { } r && (r.Length != 8 || r.Any(d => d is < -63 or > 63)) || ModeDeltas is { } m && (m.Length != 2 || m.Any(d => d is < -63 or > 63)))
            throw new ArgumentException("The AV1 loop filter has eight reference and two mode deltas, each -63 .. 63.");
    }
}

/// <summary>
/// What is added to an AV1 frame's quantizer index (-64 .. 63) for luma DC and for the DC and AC of U and of V; luma AC has the index itself. <paramref name="VDc"/> and <paramref name="VAc"/>
/// null: as U's. A negative value is a finer quantizer. Lossless frames (index 0) take no notice of them.
/// </summary>
public readonly record struct Av1QuantizerDeltas(int YDc = 0, int UDc = 0, int UAc = 0, int? VDc = null, int? VAc = null)
{
    /// <summary>V has a quantizer of its own, which the sequence header has to announce.</summary>
    internal bool Separate => (VDc ?? UDc) != UDc || (VAc ?? UAc) != UAc;

    internal void Check()
    {
        foreach (int d in new[] { YDc, UDc, UAc, VDc ?? 0, VAc ?? 0 })
            if (d is < -64 or > 63) throw new ArgumentOutOfRangeException(nameof(Av1QuantizerDeltas), "AV1 quantizer deltas are -64 .. 63.");
    }
}

/// <summary>A frame's loop filter as its header has it: the levels (0 .. 63) of luma's vertical and horizontal edges (both 0: nothing is filtered), of U and of V, and what else it has.</summary>
internal readonly record struct Av1FilterLevels(int Vertical, int Horizontal, int U, int V, Av1FilterOptions? Options = null)
{
    /// <summary>One level for luma and one for chroma.</summary>
    public static Av1FilterLevels Of(int luma, int chroma, Av1FilterOptions? options = null) => new(luma, luma, chroma, chroma, options);

    /// <summary>The frame has no loop filter; then its header has no chroma levels either.</summary>
    public bool IsOff => (Vertical | Horizontal) == 0;

    /// <summary>As the deblocking kernel reads them, a byte each: the four levels, the sharpness, whether there are deltas, and those (<see cref="Av1InterEncodeKernels.FilterLevelsKernel"/>).</summary>
    public (int A, int B, int C, int D) Packed()
    {
        var o = Options ?? new();
        int[] all = new[] { Vertical, Horizontal, U, V, o.Sharpness, o.HasDeltas ? 1 : 0 }.Concat(o.Deltas).ToArray();
        int Word(int k) => (all[4 * k] & 255) | (all[4 * k + 1] & 255) << 8 | (all[4 * k + 2] & 255) << 16 | (all[4 * k + 3] & 255) << 24;
        return (Word(0), Word(1), Word(2), Word(3));
    }
}

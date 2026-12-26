// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 global motion: one movement of the whole picture against a reference, a camera that turns, comes closer or pans, in the frame's header (global_motion_params). A block that says GLOBALMV is
// then predicted by the model, warped as WARPED_MOTION blocks are, and says neither a vector nor a filter.
//
// The model comes from the vectors that the motion search found for the 16x16 positions: the least squares fit of them all, then again and again of those that are not far from the last fit, so that
// things that move on their own drop out. Which blocks take it is one of the alternatives that Av1AlternativeKernels weighs by their real cost.
//
// Where a reference has a model, GLOBALMV is no longer the mode of a block that does not move: such a block codes its zero vector like any other. Av1FrameSeqEncodeParams.GlobalModels says which
// references have one, and until the modes are decided GLOBALMV in the mode info of a block with such a reference means that it is predicted by the model (IsGlobal).

using System.Numerics;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using DecodedHeader = SpawnDev.Codecs.Video.Av1.Decoder.Av1FrameHeader;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>What a frame's header says of the picture's movement against each of its references (global_motion_params).</summary>
internal sealed class Av1GlobalModels
{
    /// <summary>Of each name of a reference (LAST_FRAME is 1): the type, and the six numbers of the model, in 1/65536.</summary>
    private readonly int[] _types = new int[DecodedHeader.NumRefFrames];
    private readonly int[,] _params = Av1RefSlot.DefaultGmParams();

    /// <summary>The picture stands still against every reference: IDENTITY.</summary>
    internal static Av1GlobalModels None { get; } = new();

    /// <summary>The names of the references that have a model, a bit each.</summary>
    internal int Mask { get; private init; }

    /// <summary>The models of <see cref="Av1GlobalMotionKernels.SolveKernel"/>, one after the other in <paramref name="found"/>, of these references; those that no decoder could warp with are left out.</summary>
    internal static Av1GlobalModels Of(IReadOnlyList<int> names, int[] found)
    {
        int mask = 0;
        var types = new int[DecodedHeader.NumRefFrames];
        var models = Av1RefSlot.DefaultGmParams();
        for (int k = 0; k < names.Count; k++)
        {
            int at = k * Av1GlobalMotionKernels.ResultInts, name = names[k];
            if (found[at] == 0 || !Shear(found.AsSpan(at + 1, 6), new int[Av1Warp.WarpInts])) continue;
            types[name] = found[at];
            for (int n = 0; n < 6; n++) models[name, n] = found[at + 1 + n];
            mask |= 1 << name;
        }
        return mask == 0 ? None : new(types, models) { Mask = mask };
    }

    private Av1GlobalModels() { }

    private Av1GlobalModels(int[] types, int[,] models)
    {
        _types = types;
        _params = models;
    }

    /// <summary>The model with its shear parameters to <paramref name="model"/>, as the prediction has it (Av1Warp); false: it is too steep for one.</summary>
    private static bool Shear(ReadOnlySpan<int> numbers, int[] model)
    {
        numbers.CopyTo(model);
        model[Av1Warp.Valid] = Av1DecodePipelineGpu.GmShear(model, 0) ? 1 : 0;
        return model[Av1Warp.Valid] != 0;
    }

    /// <summary>What the frame meta has from <see cref="Av1FrameMeta.GmType"/> on: every reference's type, then its numbers.</summary>
    internal int[] Header()
    {
        var ints = new int[8 * 7];
        for (int name = 1; name < 8; name++)
        {
            ints[name] = _types[name];
            for (int n = 0; n < 6; n++) ints[8 + name * 6 + n] = _params[name, n];
        }
        return ints;
    }

    /// <summary>What the frame meta has from <see cref="Av1FrameMeta.GmWarp"/> on: every reference's model with its shear parameters.</summary>
    internal int[] Warps()
    {
        var ints = new int[8 * Av1Warp.WarpInts];
        var model = new int[Av1Warp.WarpInts];
        for (int name = 1; name < 8; name++)
        {
            Shear(Enumerable.Range(0, 6).Select(n => _params[name, n]).ToArray(), model);
            model.CopyTo(ints, name * Av1Warp.WarpInts);
        }
        return ints;
    }

    /// <summary>global_motion_params(): each number against that of the frame whose probabilities this one goes on from (<paramref name="before"/>; none: the picture that stands still).</summary>
    internal void Write(Av1BitWriter bw, Av1GlobalModels before)
    {
        for (int name = 1; name < 8; name++)
        {
            int type = _types[name];
            bw.WriteFlag(type != DecodedHeader.Identity);   // is_global
            if (type == DecodedHeader.Identity) continue;
            bw.WriteFlag(type == DecodedHeader.Rotzoom);    // is_rot_zoom
            if (type != DecodedHeader.Rotzoom) bw.WriteFlag(false);   // is_translation
            foreach (int n in type == DecodedHeader.Rotzoom ? new[] { 2, 3, 0, 1 } : new[] { 2, 3, 4, 5, 0, 1 })
            {
                int bits = DecodedHeader.WarpedModelPrecBits - (n < 2 ? Av1GlobalMotionKernels.ShiftBits : Av1GlobalMotionKernels.SlopeBits), one = n is 2 or 5 ? 1 << DecodedHeader.WarpedModelPrecBits : 0;
                WriteSigned(bw, Av1GlobalMotionKernels.Most, (before._params[name, n] - one) >> bits, (_params[name, n] - one) >> bits);
            }
        }
    }

    /// <summary>decode_signed_subexp_with_ref inverted: <paramref name="value"/>, from -<paramref name="most"/> to it, in the fewer bits the closer it is to <paramref name="expected"/>.</summary>
    internal static void WriteSigned(Av1BitWriter bw, int most, int expected, int value)
    {
        int n = 2 * most + 1, r = expected + most, v = value + most;
        WriteSubexp(bw, n, r << 1 <= n ? Recenter(r, v) : Recenter(n - 1 - r, n - 1 - v));
    }

    /// <summary>inverse_recenter inverted.</summary>
    private static int Recenter(int r, int v) => v > 2 * r ? v : v >= r ? (v - r) << 1 : ((r - v) << 1) - 1;

    /// <summary>decode_subexp inverted: <paramref name="value"/> of <paramref name="n"/>.</summary>
    private static void WriteSubexp(Av1BitWriter bw, int n, int value)
    {
        const int k = 3;
        for (int i = 0, from = 0; ; i++)
        {
            int bits = i > 0 ? k + i - 1 : k, size = 1 << bits;
            if (n <= from + 3 * size)
            {
                WriteNonSymmetric(bw, n - from, value - from);
                return;
            }
            bool more = value >= from + size;
            bw.WriteFlag(more);
            if (!more)
            {
                bw.WriteBits(value - from, bits);
                return;
            }
            from += size;
        }
    }

    /// <summary>ns(n) inverted.</summary>
    private static void WriteNonSymmetric(Av1BitWriter bw, int n, int value)
    {
        int bits = BitOperations.Log2((uint)n) + 1, shorter = (1 << bits) - n;
        if (value < shorter) bw.WriteBits(value, bits - 1);
        else bw.WriteBits(value + shorter, bits);
    }
}

/// <summary>The passes that find a global model and give it to blocks (see the file header).</summary>
internal static class Av1GlobalMotionKernels
{
    /// <summary>How finely the header has the model: its slopes in 1/32768, its shift in 1/64 of a pixel (GM_ALPHA_PREC_BITS, GM_TRANS_PREC_BITS), each up to <see cref="Most"/> of these steps.</summary>
    internal const int SlopeBits = 15, ShiftBits = 6, Most = 1 << 12;

    /// <summary>How often a model is fitted, each time to the vectors near the last one.</summary>
    internal const int Rounds = 8;

    /// <summary>What <see cref="SolveKernel"/> leaves of a reference: the type (0: no model), its six numbers, how far a vector may be from it to count, and how many do.</summary>
    internal const int ResultInts = 16;
    private const int TypeAt = 0, NumbersAt = 1, ReachAt = 7, CountAt = 8;

    /// <summary>The sums of a row of positions.</summary>
    internal const int RowInts = 13;

    /// <summary>Vectors of more than this many eighths of a pixel are left out: the header has no such shift.</summary>
    private const int LongestVector = 2047;

    /// <summary>
    /// Thread = a row of 16x16 positions: the sums over those whose vector (<paramref name="mvs"/>) is within reach of the last model, for the next; places are in 8 pixels from the picture's
    /// middle. <paramref name="at"/>: where the reference's results are in <paramref name="work"/>, <paramref name="rowsAt"/>: where the rows' sums are.
    /// </summary>
    public static void RowsKernel(Index1D i, ArrayView<int> mvs, ArrayView<int> work, Av1FrameSeqEncodeParams p, int at, int rowsAt, int round)
    {
        int row = i, cols = Av1InterEncodeKernels.Cols16(p), y = row * 16 + 7, down = 2 * row + 1 - ((p.FrameMiRows + 3) >> 2);
        int n = 0, sx = 0, sy = 0, su = 0, sv = 0, sxx = 0, sxy = 0, syy = 0, sxu = 0, syu = 0, sxv = 0, syv = 0, far = 0;
        for (int col = 0; col < cols; col++)
        {
            int mv = mvs[row * cols + col], u = Av1Mv.Col(mv), v = Av1Mv.Row(mv), x = col * 16 + 7, across = 2 * col + 1 - cols, distance = 0;
            if (round > 0)
            {
                int k = at + NumbersAt, du = u - (((work[k + 2] - 65536) * x + work[k + 3] * y + work[k] + 4096) >> 13), dv = v - ((work[k + 4] * x + (work[k + 5] - 65536) * y + work[k + 1] + 4096) >> 13);
                distance = (du < 0 ? -du : du) + (dv < 0 ? -dv : dv);
            }
            if (u >= -LongestVector & u <= LongestVector & v >= -LongestVector & v <= LongestVector & (round < 2 | distance <= work[at + ReachAt]))
            {
                n++;
                sx += across; sy += down; su += u; sv += v;
                sxx += across * across; sxy += across * down; syy += down * down;
                sxu += across * u; syu += down * u; sxv += across * v; syv += down * v;
                far += distance;
            }
        }
        int to = rowsAt + row * RowInts;
        work[to] = n; work[to + 1] = sx; work[to + 2] = sy; work[to + 3] = su; work[to + 4] = sv; work[to + 5] = sxx; work[to + 6] = sxy; work[to + 7] = syy;
        work[to + 8] = sxu; work[to + 9] = syu; work[to + 10] = sxv; work[to + 11] = syv; work[to + 12] = far;
    }

    /// <summary>
    /// Thread 0, after <see cref="RowsKernel"/>: the model that is closest to the vectors that count, as the header can have it: turned, scaled and shifted (ROTZOOM), or with
    /// <paramref name="affine"/> 1 any that keeps lines straight and parallel (AFFINE). No model where fewer than a third of the positions agree on it, or it only shifts.
    /// </summary>
    public static void SolveKernel(Index1D i, ArrayView<int> work, Av1FrameSeqEncodeParams p, int at, int rowsAt, int round, int affine)
    {
        int cols = Av1InterEncodeKernels.Cols16(p), rows = (p.FrameMiRows + 3) >> 2, type = 0, reach = int.MaxValue;
        long n = 0, sx = 0, sy = 0, su = 0, sv = 0, sxx = 0, sxy = 0, syy = 0, sxu = 0, syu = 0, sxv = 0, syv = 0, far = 0;
        for (int row = 0; row < rows; row++)
        {
            int from = rowsAt + row * RowInts;
            n += work[from]; sx += work[from + 1]; sy += work[from + 2]; su += work[from + 3]; sv += work[from + 4]; sxx += work[from + 5]; sxy += work[from + 6]; syy += work[from + 7];
            sxu += work[from + 8]; syu += work[from + 9]; sxv += work[from + 10]; syv += work[from + 11]; far += work[from + 12];
        }
        int a = 0, b = 0, c = 0, d = 0, shiftX = 0, shiftY = 0;   // the slopes, without the one: of x by x and y, of y by x and y
        if (n * 3 >= (long)rows * cols & n > 2)
        {
            // covariances, times n squared; those of more than 16384 positions with fewer bits
            int less = n > 16384 ? 4 : 0;
            long xx = n * sxx - sx * sx >> less, xy = n * sxy - sx * sy >> less, yy = n * syy - sy * sy >> less;
            long xu = n * sxu - sx * su >> less, yu = n * syu - sy * su >> less, xv = n * sxv - sx * sv >> less, yv = n * syv - sy * sv >> less;
            if (affine == 0)
            {
                // a vector is in eighths of a pixel, a place in 8 pixels: 64, and 512 to the header's steps
                long whole = xx + yy;
                if (whole > 0)
                {
                    a = d = Slope(Nearest(512 * (xu + yv), whole));
                    b = Slope(Nearest(512 * (yu - xv), whole));
                    c = -b;
                }
            }
            else
            {
                // each times 256 / n squared, so that products fit
                long square = n * n >> less;
                xx = (xx << 8) / square; xy = (xy << 8) / square; yy = (yy << 8) / square; xu = (xu << 8) / square; yu = (yu << 8) / square; xv = (xv << 8) / square; yv = (yv << 8) / square;
                long whole = xx * yy - xy * xy;
                if (whole > 0)
                {
                    a = Slope(Nearest(512 * (xu * yy - yu * xy), whole));
                    b = Slope(Nearest(512 * (yu * xx - xu * xy), whole));
                    c = Slope(Nearest(512 * (xv * yy - yv * xy), whole));
                    d = Slope(Nearest(512 * (yv * xx - xv * xy), whole));
                }
            }
            // the shift at the picture's corner that leaves the mean of the vectors where it is
            long placeX = 8 * sx + (8 * cols - 1) * n, placeY = 8 * sy + (8 * rows - 1) * n;
            long x = Nearest(Nearest((su << 13) - a * placeX - b * placeY, n), 1 << 16 - ShiftBits), y = Nearest(Nearest((sv << 13) - c * placeX - d * placeY, n), 1 << 16 - ShiftBits);
            if ((a | b | c | d) != 0 & x >= -Most & x <= Most & y >= -Most & y <= Most) type = affine == 0 ? DecodedHeader.Rotzoom : DecodedHeader.Affine;
            shiftX = (int)(x < -Most ? -Most : x > Most ? Most : x) << 16 - ShiftBits;
            shiftY = (int)(y < -Most ? -Most : y > Most ? Most : y) << 16 - ShiftBits;
            // from the mean distance of those that counted this time to the model they were measured against
            if (round > 0)
            {
                long next = 2 * far / n + 1;
                reach = next < 6 ? 6 : (int)next;
            }
        }
        work[at + TypeAt] = type;
        work[at + NumbersAt] = shiftX;
        work[at + NumbersAt + 1] = shiftY;
        work[at + NumbersAt + 2] = 65536 + a;
        work[at + NumbersAt + 3] = b;
        work[at + NumbersAt + 4] = c;
        work[at + NumbersAt + 5] = 65536 + d;
        work[at + ReachAt] = reach;
        work[at + CountAt] = (int)n;
    }

    /// <summary>A slope in the header's steps, as far as it goes, in 1/65536.</summary>
    private static int Slope(long steps) => (int)(steps < -Most ? -Most : steps > Most ? Most : steps) << 16 - SlopeBits;

    /// <summary>The number closest to <paramref name="a"/> / <paramref name="b"/> (which is above 0).</summary>
    private static long Nearest(long a, long b) => a < 0 ? -((-a + (b >> 1)) / b) : (a + (b >> 1)) / b;

    /// <summary>Whether a reference has a model in this frame.</summary>
    internal static bool Has(Av1FrameSeqEncodeParams p, int reference) => ((p.GlobalModels >> reference) & 1) != 0;

    /// <summary>Until the modes are decided: whether the block at <paramref name="m"/> in the mode info is predicted by its reference's model.</summary>
    internal static bool IsGlobal(ArrayView<int> mi, int m, Av1FrameSeqEncodeParams p)
        => (p.GlobalModels >> mi[m + Av1Mi.RefFrame] & 1) != 0 & mi[m + Av1Mi.YMode] == Av1InterEncodeKernels.GlobalMvMode & mi[m + Av1Mi.RefFrame1] <= 0;

    /// <summary>The mode that a block of one reference has until the modes are decided, by its vector.</summary>
    internal static int ModeOf(Av1FrameSeqEncodeParams p, int reference, int vector) => vector == 0 & !Has(p, reference) ? Av1InterEncodeKernels.GlobalMvMode : Av1InterEncodeKernels.NewMvMode;

    /// <summary>The same of a block of two; <paramref name="vectors"/>: both vectors' bits.</summary>
    internal static int PairModeOf(Av1FrameSeqEncodeParams p, int first, int second, int vectors)
        => vectors == 0 & !(Has(p, first) | Has(p, second)) ? Av1InterEncodeKernels.GlobalGlobalMvMode : Av1InterEncodeKernels.NewNewMvMode;

    /// <summary>
    /// The vector that a block gives by GLOBALMV and is moved by: 0 where its reference has no model (with <paramref name="second"/>: neither), that of the model at its middle where it is too small to
    /// be warped (gm_get_motion_vector). <see cref="Av1Mv.Invalid"/>, which no block has: the mode means another prediction (<see cref="IsGlobal"/>).
    /// </summary>
    internal static int VectorOf(ArrayView<int> constants, Av1FrameSeqEncodeParams p, int reference, int second, int bsize, int w4, int h4, int miRow, int miCol)
    {
        bool pair = second > 0;
        int vector = 0;
        if (Has(p, reference) | (pair & Has(p, pair ? second : 0)))
        {
            vector = Av1Mv.Invalid;
            if (!pair & (w4 == 1 | h4 == 1)) vector = MotionAt(constants, reference, bsize, miRow, miCol);
        }
        return vector;
    }

    private static int MotionAt(ArrayView<int> constants, int reference, int bsize, int miRow, int miCol)
        => Av1MvRef.GlobalMotionMv(constants, constants.SubView(Av1InterEncodeKernels.TabAt, constants.IntLength - Av1InterEncodeKernels.TabAt), reference, bsize, miRow, miCol);

    /// <summary>
    /// Thread = mode-info cell, one of Av1AlternativeKernels' alternatives: the cell of a block with one reference that has a model is predicted by it. <paramref name="ownFilters"/> 1: the blocks say
    /// their filters, and this one, which says none, has the regular one.
    /// </summary>
    public static void ProposeKernel(Index1D i, ArrayView<int> mi, ArrayView<int> constants, Av1FrameSeqEncodeParams p, int ownFilters)
    {
        int m = i * Av1Mi.Stride, reference = mi[m + Av1Mi.RefFrame];
        if (reference <= 0 | mi[m + Av1Mi.RefFrame1] > 0 | mi[m + Av1SegmentKernels.Rule] != 0) return;
        if (!Has(p, reference)) return;
        mi[m + Av1Mi.YMode] = Av1InterEncodeKernels.GlobalMvMode;
        mi[m + Av1Mi.MotionMode] = 0;
        Settle(mi, constants, m, ownFilters);
    }

    /// <summary>Thread = mode-info cell, when blocks have been merged or filters chosen: a block that is predicted by a model has the vector of its middle, for those that predict theirs from it.</summary>
    public static void SettleKernel(Index1D i, ArrayView<int> mi, ArrayView<int> constants, Av1FrameSeqEncodeParams p, int ownFilters)
    {
        int m = i * Av1Mi.Stride;
        if (IsGlobal(mi, m, p)) Settle(mi, constants, m, ownFilters);
    }

    private static void Settle(ArrayView<int> mi, ArrayView<int> constants, int m, int ownFilters)
    {
        int origin = mi[m + Av1Mi.Origin];
        mi[m + Av1Mi.Mv0] = MotionAt(constants, mi[m + Av1Mi.RefFrame], mi[m + Av1Mi.BSize] - 1, origin >> 16, origin & 0xFFFF);
        if (ownFilters != 0) mi[m + Av1Mi.InterpFilter] = 0;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// The motion field of a frame (use_ref_frame_mvs; av1_setup_motion_field): the vectors of frames that were coded before, carried on to where their blocks would be in this frame if they went on
// moving as they did. A block takes the ones at its own place among the vectors its neighbours predict (Av1MvRef.Find). Which frames give theirs is for the host to choose, from when each
// is shown; the projection itself is Av1ReconKernels.ProjectMotionFieldKernel. The decoder and the encoder choose here alike.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>What the decoder and the encoder share of the motion field, and what the encoder keeps for it.</summary>
internal static class Av1MotionField
{
    /// <summary>The most projections of a frame, and the ints of one: when its frame is shown before this one, the direction, and how long before that frame each of its references was shown.</summary>
    internal const int MostPasses = 5, PassInts = 9;

    /// <summary>What is known of the frame in a slot: whether there is one, whether its vectors can be used (an inter frame of the same size), when it is shown, and when its references (by name) were.</summary>
    internal readonly record struct Kept(bool There, bool Usable, int Hint, int[] References);

    /// <summary>
    /// The projections of a frame that is shown at <paramref name="current"/>, in their order, a later one over an earlier one: the slot whose vectors are carried on, and the kernel's numbers.
    /// <paramref name="slotOf"/> and <paramref name="hintOf"/>: a reference's slot and time by its name (1: LAST_FRAME to 7: ALTREF_FRAME). <paramref name="distance"/>: get_relative_dist.
    /// </summary>
    internal static List<(int Slot, int[] Pass)> Passes(int current, Func<int, int> slotOf, Func<int, int> hintOf, Func<int, Kept> kept, Func<int, int, int> distance)
    {
        var passes = new List<(int, int[])>();
        bool Project(int name, int direction)
        {
            int slot = slotOf(name);
            var frame = kept(slot);
            if (!frame.There || !frame.Usable) return false;
            if (passes.Count > 0 && passes[^1].Item1 == slot && passes[^1].Item2[1] == direction) return true;   // two names of one frame: the same once more
            var pass = new int[PassInts];
            pass[0] = distance(frame.Hint, current);
            pass[1] = direction;
            for (int r = 1; r <= 7; r++) pass[1 + r] = distance(frame.Hint, frame.References[r]);
            passes.Add((slot, pass));
            return true;
        }
        int left = 2;   // MFMV_STACK_SIZE - 1
        var last = kept(slotOf(1));
        if (last.There)
        {
            if (last.References[7] != hintOf(4)) Project(1, 2);   // (else the last frame lies over the one GOLDEN_FRAME is)
            left--;
        }
        if (distance(hintOf(5), current) > 0 && Project(5, 0)) left--;
        if (distance(hintOf(6), current) > 0 && Project(6, 0)) left--;
        if (distance(hintOf(7), current) > 0 && left >= 0 && Project(7, 0)) left--;
        if (left >= 0) Project(2, 2);
        return passes;
    }

    /// <summary>The ints of a field: a vector and how many frames it goes over for each 8x8 unit, and the rows and columns the search may look past the picture.</summary>
    internal static int FieldInts(int miRows, int miCols) => ((miRows + 32) >> 1) * (((miCols + 31) & ~31) >> 1) * 2;

    /// <summary>
    /// The encoder's vectors for later frames, as the decoder keeps them (av1_copy_frame_mvs): thread = 8x8 unit, the vector of its last block (its last cell's) and the reference's name (-1: none) to <paramref name="kept"/> from
    /// <paramref name="at"/> on. The second of a pair's counts where both can be used; none that goes into a frame shown later (<paramref name="ahead"/> 1: ALTREF_FRAME is one) or that is 512
    /// pixels long.
    /// </summary>
    public static void KeepKernel(Index1D i, ArrayView<int> mi, ArrayView<int> kept, int at, Av1FrameSeqEncodeParams p, int ahead)
    {
        const int Longest = (1 << 12) - 1;   // REFMVS_LIMIT
        int cols = p.FrameMiCols >> 1, row = i / cols, cell = ((row * 2 + 1) * p.FrameMiCols + (i - row * cols) * 2 + 1) * Av1Mi.Stride, vector = 0, name = -1;
        for (int k = 0; k < 2; k++)
        {
            int reference = mi[cell + (k == 0 ? Av1Mi.RefFrame : Av1Mi.RefFrame1)], mv = mi[cell + (k == 0 ? Av1Mi.Mv0 : Av1Mi.Mv1)], r = Av1Mv.Row(mv), c = Av1Mv.Col(mv);
            if ((reference > 0) & (ahead == 0 | reference != Av1InterEncodeKernels.AheadFrame) & r <= Longest & r >= -Longest & c <= Longest & c >= -Longest)
            {
                vector = mv;
                name = reference;
            }
        }
        kept[at + i * 2] = vector;
        kept[at + i * 2 + 1] = name;
    }
}

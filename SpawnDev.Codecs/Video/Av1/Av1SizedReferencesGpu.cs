// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// AV1 encoder, references that are not as large as the frame that is coded (AV1 spec 5.9.7, 7.9.3, 7.11.3.3): frames of one stream can be coded in several sizes without a key frame between them
// (libaom's resize-mode), and with super-resolution what is coded is narrower than its references. A decoder predicts from them scaled.
//
// Everything in the encoder that chooses (motion search, shapes, filters) looks at a copy of each reference in the size of the frame. The references themselves are here, each as large as it is
// shown, and the prediction is the decoder's own from them (Av1InterPred).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>The reference slots of a stream whose frames have several sizes.</summary>
internal sealed class Av1SizedReferencesGpu : IDisposable
{
    // what a frame's meta says of a reference, for each slot: three planes' places, strides, widths and heights, then the scales, the steps and whether it is scaled
    private const int Places = 0, Strides = 3, Widths = 6, Heights = 9, ScaleX = 12, ScaleY = 13, StepX = 14, StepY = 15, IsScaled = 16, SlotInts = 17;

    private readonly Accelerator _acc;
    private readonly int _slotInts;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _all, _table, _meta;
    private readonly Held?[] _held;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>? _place;

    /// <summary>The frame in a slot: its layout, the size it is to be shown at, and the 4x4 columns and rows of what was coded of it.</summary>
    public sealed record Held(Av1FrameSeqEncodeParams Layout, (int Width, int Height) Render, int MiCols, int MiRows);

    /// <summary>All references, one behind the other, and the frame's meta that says where they are and how they are scaled (<see cref="PlaceReferences"/>).</summary>
    public ArrayView1D<int, Stride1D.Dense> References => _all.View;
    /// <summary>See <see cref="References"/>.</summary>
    public ArrayView1D<int, Stride1D.Dense> Meta => _meta.View;

    /// <summary>What is in a slot.</summary>
    public Held this[int slot] => _held[slot] ?? throw new InvalidOperationException($"There is no frame in slot {slot}.");

    /// <summary><paramref name="slots"/> slots for frames as large as <paramref name="largest"/> or smaller.</summary>
    public Av1SizedReferencesGpu(Accelerator accelerator, Av1FrameSeqEncodeParams largest, int slots)
    {
        _acc = accelerator;
        _slotInts = (Ints(largest) + 63) & ~63;   // where WebGPU can bind a view
        _held = new Held?[slots];
        _all = _acc.Allocate1D<int>((long)_slotInts * slots);
        _table = _acc.Allocate1D<int>(SlotInts * slots);
        _meta = _acc.Allocate1D<int>(Av1FrameMeta.Size);
    }

    /// <summary>The samples of a reconstruction.</summary>
    public static int Ints(Av1FrameSeqEncodeParams p) => checked(p.ReconVOff + (p.ReconWidth >> Av1InterEncodeKernels.SsX(p, 2)) * (p.ReconHeight >> Av1InterEncodeKernels.SsY(p, 2)));

    /// <summary>The layout of a picture of <paramref name="width"/> x <paramref name="height"/> in the format of <paramref name="like"/>; its blocks and tiles are not set.</summary>
    public static Av1FrameSeqEncodeParams Layout(Av1FrameSeqEncodeParams like, int width, int height)
    {
        var p = like;
        int ssx = Av1InterEncodeKernels.SsX(like, 1), ssy = Av1InterEncodeKernels.SsY(like, 1);
        (p.Width, p.Height, p.ChromaWidth, p.ChromaHeight) = (width, height, (width + ssx) >> ssx, (height + ssy) >> ssy);
        p.YPlaneOff = 0;
        p.UPlaneOff = checked(width * height);
        p.VPlaneOff = p.UPlaneOff + p.ChromaWidth * p.ChromaHeight;
        (p.ReconWidth, p.ReconHeight) = ((width + 7) & ~7, (height + 7) & ~7);
        p.ReconUOff = p.ReconWidth * p.ReconHeight;
        p.ReconVOff = p.ReconUOff + (p.ReconWidth >> ssx) * (p.ReconHeight >> ssy);
        return p;
    }

    /// <summary>Loads the kernel.</summary>
    public async Task LoadAsync()
        => _place ??= await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(PlaceKernel);

    /// <summary>The frame in <paramref name="slot"/>, as large as it is shown.</summary>
    public ArrayView1D<int, Stride1D.Dense> Slot(int slot) => _all.View.SubView((long)slot * _slotInts, Ints(this[slot].Layout));

    /// <summary><paramref name="frame"/>, a reconstruction as <paramref name="layout"/> says, is the reference in <paramref name="slot"/> from now on.</summary>
    public void Keep(int slot, ArrayView1D<int, Stride1D.Dense> frame, Av1FrameSeqEncodeParams layout, (int Width, int Height) render, int miCols, int miRows)
    {
        _held[slot] = new(layout, render, miCols, miRows);
        Slot(slot).CopyFrom(frame.SubView(0, Ints(layout)));
    }

    private static int Scale(int reference, int coded) => (int)((((long)reference << 14) + coded / 2) / coded);   // av1_setup_scale_factors_for_frame

    /// <summary>Whether a frame of which <paramref name="width"/> x <paramref name="height"/> is coded predicts from <paramref name="slot"/> scaled.</summary>
    public bool Scaled(int slot, int width, int height) => Scale(this[slot].Layout.Width, width) != 1 << 14 | Scale(this[slot].Layout.Height, height) != 1 << 14;

    /// <summary>A frame begins of which <paramref name="width"/> x <paramref name="height"/> is coded: how the frames in the slots are scaled for it. Nothing that was launched may still run.</summary>
    public void Begin(int width, int height)
    {
        var table = new int[_table.Length];
        for (int slot = 0; slot < _held.Length; slot++)
        {
            if (_held[slot]?.Layout is not { } p) continue;
            var t = table.AsSpan(slot * SlotInts, SlotInts);
            for (int plane = 0; plane < 3; plane++)
            {
                t[Places + plane] = slot * _slotInts + (plane == 0 ? 0 : plane == 1 ? p.ReconUOff : p.ReconVOff);
                t[Strides + plane] = p.ReconWidth >> Av1InterEncodeKernels.SsX(p, plane);
                t[Widths + plane] = plane == 0 ? p.Width : p.ChromaWidth;
                t[Heights + plane] = plane == 0 ? p.Height : p.ChromaHeight;
            }
            (int x, int y) = (Scale(p.Width, width), Scale(p.Height, height));
            (t[ScaleX], t[ScaleY], t[StepX], t[StepY], t[IsScaled]) = (x, y, (x + 8) >> 4, (y + 8) >> 4, x != 1 << 14 | y != 1 << 14 ? 1 : 0);
        }
        _table.View.CopyFromCPU(table);
    }

    /// <summary>The frame's <paramref name="meta"/> as it is now, whose references are <paramref name="slotInts"/> apart, to <see cref="Meta"/>, for the ones here.</summary>
    public void PlaceReferences(ArrayView1D<int, Stride1D.Dense> meta, int slotInts)
        => _place!(new Index1D(Av1FrameMeta.Size), meta.SubView(0, Av1FrameMeta.Size), _meta.View, _table.View, slotInts);

    /// <summary>Thread = an int of the frame's meta.</summary>
    public static void PlaceKernel(Index1D i, ArrayView<int> from, ArrayView<int> to, ArrayView<int> table, int slotInts)
    {
        // which of a slot's numbers it is, and of which reference by its name; those of the frame itself (0) stay
        int k = i, name = 0, number = -1;
        if (k >= Av1FrameMeta.RefPlaneAt & k < Av1FrameMeta.RefPlaneAt + 24) { k -= Av1FrameMeta.RefPlaneAt; name = k / 3; number = Places + k % 3; }
        else if (k >= Av1FrameMeta.RefPlaneStride & k < Av1FrameMeta.RefPlaneStride + 24) { k -= Av1FrameMeta.RefPlaneStride; name = k / 3; number = Strides + k % 3; }
        else if (k >= Av1FrameMeta.RefPlaneW & k < Av1FrameMeta.RefPlaneW + 24) { k -= Av1FrameMeta.RefPlaneW; name = k / 3; number = Widths + k % 3; }
        else if (k >= Av1FrameMeta.RefPlaneH & k < Av1FrameMeta.RefPlaneH + 24) { k -= Av1FrameMeta.RefPlaneH; name = k / 3; number = Heights + k % 3; }
        else if (k >= Av1FrameMeta.RefScaleX & k < Av1FrameMeta.RefScaleX + 8) { name = k - Av1FrameMeta.RefScaleX; number = ScaleX; }
        else if (k >= Av1FrameMeta.RefScaleY & k < Av1FrameMeta.RefScaleY + 8) { name = k - Av1FrameMeta.RefScaleY; number = ScaleY; }
        else if (k >= Av1FrameMeta.RefStepX & k < Av1FrameMeta.RefStepX + 8) { name = k - Av1FrameMeta.RefStepX; number = StepX; }
        else if (k >= Av1FrameMeta.RefStepY & k < Av1FrameMeta.RefStepY + 8) { name = k - Av1FrameMeta.RefStepY; number = StepY; }
        else if (k >= Av1FrameMeta.RefScaled & k < Av1FrameMeta.RefScaled + 8) { name = k - Av1FrameMeta.RefScaled; number = IsScaled; }
        int slot = from[Av1FrameMeta.RefPlaneAt + name * 3] / slotInts, value = from[i];
        if (name > 0 & number >= 0) value = table[slot * SlotInts + (number < 0 ? 0 : number)];
        to[i] = value;
    }

    public void Dispose()
    {
        _all.Dispose(); _table.Dispose(); _meta.Dispose();
    }
}

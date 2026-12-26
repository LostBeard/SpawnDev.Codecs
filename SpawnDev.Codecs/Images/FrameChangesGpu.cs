// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Which part of an animation's frame has to be drawn when the frame before it is still on the canvas. For encoders whose format has frames that cover only a rectangle and
// can clear it before the next one.
//
//   RowKernel   (1 thread per row of a frame)   from where to where the row differs from the same row of the frame before
//   FoldKernel  (1 thread per frame)            the rows' spans to rectangles
// The host gets 13 ints per frame and decides on the rectangles (Plan).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images;

/// <summary>The pixels from (X0, Y0) up to, but without, (X1, Y1).</summary>
internal readonly record struct PixelBox(int X0, int Y0, int X1, int Y1)
{
    public bool IsEmpty => X0 >= X1 || Y0 >= Y1;
    public int Width => X1 - X0;
    public int Height => Y1 - Y0;
    public int Area => Width * Height;

    /// <summary>The smallest box around both.</summary>
    public PixelBox With(PixelBox other) => IsEmpty ? other : other.IsEmpty ? this
        : new(Math.Min(X0, other.X0), Math.Min(Y0, other.Y0), Math.Max(X1, other.X1), Math.Max(Y1, other.Y1));

    /// <summary>What is in both.</summary>
    public PixelBox Within(PixelBox other) => new(Math.Max(X0, other.X0), Math.Max(Y0, other.Y0), Math.Min(X1, other.X1), Math.Min(Y1, other.Y1));
}

/// <summary>How a frame differs from the one before it.</summary>
/// <param name="Changed">Around the opaque pixels that were transparent or had another colour.</param>
/// <param name="Vanished">Around the transparent pixels that were opaque.</param>
/// <param name="Opaque">Around the opaque pixels.</param>
/// <param name="ChangedPixels">The number of pixels that <paramref name="Changed"/> is around.</param>
internal readonly record struct FrameChange(PixelBox Changed, PixelBox Vanished, PixelBox Opaque, int ChangedPixels);

/// <summary>What of a frame goes into the file.</summary>
/// <param name="Box">Its rectangle; never empty.</param>
/// <param name="Clear">The rectangle is made transparent before the next frame.</param>
/// <param name="HasUnchanged">Pixels of the rectangle show the right colour without being drawn.</param>
/// <param name="ChangedPixels">If <see cref="HasUnchanged"/>: the number of the others.</param>
internal readonly record struct FramePart(PixelBox Box, bool Clear, bool HasUnchanged, int ChangedPixels);

/// <summary>Finds the changed rectangles of animations.</summary>
internal sealed class FrameChangesGpu : IDisposable
{
    private const int RowInts = 4, FrameInts = 13;
    private const int PixelsPerLaunch = 1 << 24;
    private const long BytesPerGroup = 1 << 26;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<int> _rows, _boxes;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int, int> _row = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _fold = null!;
    private Task? _kernelsLoad;

    public FrameChangesGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _rows = new StageBuffer<int>(accelerator);
        _boxes = new StageBuffer<int>(accelerator);
    }

    /// <summary>Loads the kernels once.</summary>
    public Task EnsureKernelsAsync()
    {
        var a = _accelerator;
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(a, () => KernelLoadBatch.TogetherAsync(a,
                async () => _row = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int, int, int>(RowKernel),
                async () => _fold = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(FoldKernel)));
        return _kernelsLoad;
    }

    /// <summary>
    /// The parts to store of <paramref name="frames"/> RGBA8 pictures, one behind the other in <paramref name="rgba"/>. Pixels with alpha below
    /// <paramref name="threshold"/> are transparent, the others opaque.
    /// </summary>
    public async Task<FramePart[]> FindAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, int frames, int threshold)
    {
        await EnsureKernelsAsync();
        long frameBytes = (long)width * height * 4;
        int together = (int)Math.Clamp(BytesPerGroup / frameBytes - 1, 1, frames);
        int rowsPerLaunch = Math.Max(1, PixelsPerLaunch / width);
        var rows = _rows.Ensure((long)together * height * RowInts);
        var boxes = _boxes.Ensure((long)frames * FrameInts);
        for (int f = 1; f < frames; f += together)
        {
            int n = Math.Min(together, frames - f);
            var view = rgba.SubView((f - 1) * frameBytes, (n + 1) * frameBytes);
            for (int y = 0; y < n * height; y += rowsPerLaunch)
            {
                _row(Math.Min(rowsPerLaunch, n * height - y), view, rows, width, height, threshold, y);
                await _pacer.LaunchedAsync();
            }
            _fold(n, rows, boxes, height, f);
        }
        await _accelerator.SynchronizeAsync();
        var found = await boxes.SubView(0, (long)frames * FrameInts).CopyToHostAsync();
        var changes = new FrameChange[frames];
        for (int f = 1; f < frames; f++)
        {
            PixelBox Box(int at) => new(found[f * FrameInts + at], found[f * FrameInts + at + 1], found[f * FrameInts + at + 2], found[f * FrameInts + at + 3]);
            changes[f] = new FrameChange(Box(0), Box(4), Box(8), found[f * FrameInts + 12]);
        }
        return Plan(width, height, changes);
    }

    /// <summary>
    /// The first frame is whole. A later one has what has changed, and, if the one before it was cleared, all of its pixels that were cleared with it. A frame is cleared
    /// if the next one has transparent pixels where it is opaque; it covers them then.
    /// </summary>
    internal static FramePart[] Plan(int width, int height, FrameChange[] changes)
    {
        var parts = new FramePart[changes.Length];
        parts[0] = new FramePart(new PixelBox(0, 0, width, height), false, false, 0);
        for (int f = 1; f < changes.Length; f++)
        {
            var c = changes[f];
            var box = c.Changed;
            if (!c.Vanished.IsEmpty)
            {
                var last = parts[f - 1];
                parts[f - 1] = last = last with { Box = last.Box.With(c.Vanished), Clear = true };
                box = box.With(c.Opaque.Within(last.Box));
            }
            parts[f] = new FramePart(box, false, c.Vanished.IsEmpty, c.ChangedPixels);
        }
        for (int f = 0; f < parts.Length; f++)
        {
            var part = parts[f];
            if (part.Box.IsEmpty) part = part with { Box = new PixelBox(0, 0, 1, 1) };
            parts[f] = part with { HasUnchanged = part.HasUnchanged && part.ChangedPixels < part.Box.Area };
        }
        return parts;
    }

    /// <summary>A row's spans of changed, vanished and opaque pixels, each its first and the one after its last in 16 bits, and the number of changed ones.</summary>
    private static void RowKernel(Index1D index, ArrayView<byte> rgba, ArrayView<int> rows, int width, int height, int threshold, int first)
    {
        int row = first + index.X;
        int before = row * width * 4, after = before + width * height * 4;      // the row in its frame's predecessor, and in the frame
        int changed0 = 0xFFFF, changed1 = 0, gone0 = 0xFFFF, gone1 = 0, opaque0 = 0xFFFF, opaque1 = 0, count = 0;
        for (int x = 0; x < width; x++)
        {
            int p = before + x * 4, q = after + x * 4;
            bool was = rgba[p + 3] >= threshold, now = rgba[q + 3] >= threshold;
            bool same = (rgba[p] == rgba[q]) & (rgba[p + 1] == rgba[q + 1]) & (rgba[p + 2] == rgba[q + 2]);
            if (now)
            {
                opaque0 = Math.Min(opaque0, x);
                opaque1 = x + 1;
                if (!(was & same))
                {
                    changed0 = Math.Min(changed0, x);
                    changed1 = x + 1;
                    count++;
                }
            }
            else if (was)
            {
                gone0 = Math.Min(gone0, x);
                gone1 = x + 1;
            }
        }
        rows[row * RowInts] = changed0 | (changed1 << 16);
        rows[row * RowInts + 1] = gone0 | (gone1 << 16);
        rows[row * RowInts + 2] = opaque0 | (opaque1 << 16);
        rows[row * RowInts + 3] = count;
    }

    private static void FoldKernel(Index1D index, ArrayView<int> rows, ArrayView<int> boxes, int height, int firstFrame)
    {
        int from = index.X * height, to = (firstFrame + index.X) * FrameInts;
        for (int kind = 0; kind < 3; kind++)
        {
            int x0 = 0xFFFF, x1 = 0, y0 = 0xFFFF, y1 = 0;
            for (int y = 0; y < height; y++)
            {
                int span = rows[(from + y) * RowInts + kind];
                int end = (span >> 16) & 0xFFFF;
                if (end > 0)
                {
                    x0 = Math.Min(x0, span & 0xFFFF);
                    x1 = Math.Max(x1, end);
                    y0 = Math.Min(y0, y);
                    y1 = y + 1;
                }
            }
            boxes[to + kind * 4] = x0;
            boxes[to + kind * 4 + 1] = y0;
            boxes[to + kind * 4 + 2] = x1;
            boxes[to + kind * 4 + 3] = y1;
        }
        int count = 0;
        for (int y = 0; y < height; y++) count += rows[(from + y) * RowInts + 3];
        boxes[to + 12] = count;
    }

    /// <summary>Releases the buffers.</summary>
    public void Dispose()
    {
        _rows.Dispose();
        _boxes.Dispose();
    }
}

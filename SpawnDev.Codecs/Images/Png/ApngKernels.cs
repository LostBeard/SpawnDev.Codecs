// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The kernels that only animated PNG files need (PNG third edition, "APNG"); they load with the first animation, not with
// the first picture:
//
//   FrameScan   (resumable, 1 thread)  walks the chunk table of the PNG scan: one record per fcTL, one entry per IDAT /
//                                      fdAT chunk of a frame, sequence numbers and rectangles checked.
//   ClearRect   (1 thread per pixel)   a rectangle to transparent black.
//   CopyRect    (1 thread per pixel)   a rectangle from one picture to another (blend "source", save and restore).
//   Over        (1 thread per pixel)   a frame over the canvas by the PNG specification's formula, rounded to the nearest
//                                      value, 8 and 16 bits, in 32-bit integers.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Png;

/// <summary>Fields of a frame record (<see cref="Stride"/> ints per frame).</summary>
internal static class ApngFrame
{
    public const int Width = 0;
    public const int Height = 1;
    public const int X = 2;
    public const int Y = 3;
    public const int DelayNumerator = 4;
    /// <summary>As stored: 0 means 100.</summary>
    public const int DelayDenominator = 5;
    /// <summary>0 none, 1 background, 2 previous.</summary>
    public const int Dispose = 6;
    /// <summary>0 source, 1 over.</summary>
    public const int Blend = 7;
    /// <summary>The frame's first entry in the data table.</summary>
    public const int FirstPiece = 8;
    /// <summary>Chunks of image data.</summary>
    public const int PieceCount = 9;
    /// <summary>Bytes of the frame's zlib stream.</summary>
    public const int Bytes = 10;
    /// <summary>1: the data are the file's IDAT chunks.</summary>
    public const int FromIdat = 11;
    public const int Stride = 12;
}

/// <summary>Loads and launches the kernels of animated PNG files.</summary>
internal sealed class ApngKernels
{
    /// <summary>Chunks one frame scan launch walks at most.</summary>
    public const int ScanChunks = 4096;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _frameScan = null!;
    private Action<Index1D, ArrayView<byte>, int, int, int, int, int> _clearRect = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, int, int> _copyRect = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int> _over = null!;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private Task? _kernelsLoad;

    public ApngKernels(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
    }

    /// <summary>Load the kernels once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _frameScan = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(FrameScanKernel),
            async () => _clearRect = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, int, int, int, int, int>(ClearRectKernel),
            async () => _copyRect = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int, int, int, int>(CopyRectKernel),
            async () => _over = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, int, int, int, int, int>(OverKernel));
    }

    /// <summary>
    /// The frames of a scanned file whose chunk table holds <paramref name="chunkCount"/> chunks: records into <paramref name="frames"/>
    /// (<see cref="ApngFrame.Stride"/> ints for each of the file's declared frames), their data chunks into <paramref name="data"/> (3 ints each: file
    /// offset, start in the frame's zlib stream, length), counts and errors into <paramref name="meta"/>. Runs once after each chunk scan.
    /// </summary>
    public async ValueTask ScanFramesAsync(
        ArrayView<byte> file, ArrayView<int> chunks, int chunkCount, ArrayView<int> frames, ArrayView<int> data, ArrayView<int> meta)
    {
        for (int at = 0; at < chunkCount; at += ScanChunks)
        {
            _frameScan(1, file, chunks, frames, data, meta);
            await _pacer.LaunchedAsync();
        }
    }

    /// <summary>The rectangle at (<paramref name="x"/>, <paramref name="y"/>) of a picture of <paramref name="stride"/> pixels a row to transparent black.</summary>
    public void ClearRect(ArrayView<byte> picture, int stride, int x, int y, int width, int height, bool wide)
        => _clearRect(width * height, picture, stride, x, y, width, wide ? 1 : 0);

    /// <summary>A rectangle of <paramref name="from"/> into <paramref name="to"/>.</summary>
    public void CopyRect(
        ArrayView<byte> from, int fromStride, int fromX, int fromY,
        ArrayView<byte> to, int toStride, int toX, int toY, int width, int height, bool wide)
        => _copyRect(width * height, from, to, fromStride, fromX, fromY, toStride, toX, toY, width, wide ? 1 : 0);

    /// <summary>The tightly packed <paramref name="frame"/> over the canvas at (<paramref name="x"/>, <paramref name="y"/>).</summary>
    public void Over(ArrayView<byte> canvas, int stride, int x, int y, ArrayView<byte> frame, int width, int height, bool wide)
        => _over(width * height, canvas, frame, stride, x, y, width, wide ? 1 : 0);

    // ------------------------------------------------------------------
    // Frame scan
    // ------------------------------------------------------------------

    private static uint Be32(ArrayView<byte> f, int p) => ((uint)f[p] << 24) | ((uint)f[p + 1] << 16) | ((uint)f[p + 2] << 8) | f[p + 3];

    private static int Be16(ArrayView<byte> f, int p) => (f[p] << 8) | f[p + 1];

    /// <summary>
    /// Walks up to <see cref="ScanChunks"/> chunks from <see cref="PngMeta.FrameScanPos"/>. A frame is an fcTL chunk and the data after it: the IDAT chunks when the
    /// fcTL stands before them (the picture other programs show is the first frame then), or fdAT chunks. fcTL and fdAT share one sequence of numbers. What comes
    /// after the declared number of frames is not looked at.
    /// </summary>
    private static void FrameScanKernel(
        Index1D _, ArrayView<byte> file, ArrayView<int> chunks, ArrayView<int> frames, ArrayView<int> data, ArrayView<int> meta)
    {
        int count = meta[PngMeta.ChunkCount];
        int declared = meta[PngMeta.ApngFrames];
        int i = meta[PngMeta.FrameScanPos];
        int found = meta[PngMeta.FrameCount];
        int pieces = meta[PngMeta.FrameDataCount];
        int sequence = meta[PngMeta.FrameSequence];
        int err = meta[PngMeta.FrameError];
        int end = i + ScanChunks;
        if (end > count) end = count;
        while ((i < end) & (err == 0))
        {
            uint type = (uint)chunks[i * 4 + 0];
            int at = chunks[i * 4 + 1];
            int length = chunks[i * 4 + 2];
            int e = (found - 1) * ApngFrame.Stride;
            bool control = type == PngKernels.TypeFctl;
            bool idat = type == PngKernels.TypeIdat;
            bool fdat = type == PngKernels.TypeFdat;
            if (control & (found >= declared))
            {
                i = count;
            }
            else if (control & (length != 26))
            {
                err = (int)PngError.BadFrame;
                found++;   // the error is this frame's
            }
            else if (control)
            {
                if (Be32(file, at) != (uint)sequence) err = (int)PngError.BadFrameOrder;
                sequence++;
                uint width = Be32(file, at + 4);
                uint height = Be32(file, at + 8);
                uint x = Be32(file, at + 12);
                uint y = Be32(file, at + 16);
                int dispose = file[at + 24];
                int blend = file[at + 25];
                uint canvasWidth = (uint)meta[PngMeta.Width];
                uint canvasHeight = (uint)meta[PngMeta.Height];
                bool bad = (width == 0) | (height == 0) | (width > canvasWidth) | (height > canvasHeight) | (dispose > 2) | (blend > 1);
                if (!bad) bad = (x > canvasWidth - width) | (y > canvasHeight - height);
                if (bad) err = (int)PngError.BadFrame;
                int f = found * ApngFrame.Stride;
                frames[f + ApngFrame.Width] = (int)width;
                frames[f + ApngFrame.Height] = (int)height;
                frames[f + ApngFrame.X] = (int)x;
                frames[f + ApngFrame.Y] = (int)y;
                frames[f + ApngFrame.DelayNumerator] = Be16(file, at + 20);
                frames[f + ApngFrame.DelayDenominator] = Be16(file, at + 22);
                frames[f + ApngFrame.Dispose] = dispose;
                frames[f + ApngFrame.Blend] = blend;
                frames[f + ApngFrame.FirstPiece] = pieces;
                frames[f + ApngFrame.PieceCount] = 0;
                frames[f + ApngFrame.Bytes] = 0;
                frames[f + ApngFrame.FromIdat] = 0;
                found++;
            }
            else if ((idat & (found > 0)) | fdat)
            {
                int skip = 0;
                if (fdat)
                {
                    skip = 4;
                    if (length < 4) err = (int)PngError.BadFrame;
                    else if (Be32(file, at) != (uint)sequence) err = (int)PngError.BadFrameOrder;
                    sequence++;
                }
                if (found == 0)
                {
                    err = (int)PngError.BadFrameOrder;
                }
                else
                {
                    int had = frames[e + ApngFrame.PieceCount];
                    int fromIdat = frames[e + ApngFrame.FromIdat];
                    // the IDAT chunks belong to the first frame alone, and only to one that covers the picture; a frame's data are of one kind
                    if (idat & (found > 1)) err = (int)PngError.BadFrameOrder;
                    if ((had > 0) & ((fromIdat != 0) != idat)) err = (int)PngError.BadFrameOrder;
                    bool whole = (frames[e + ApngFrame.Width] == meta[PngMeta.Width]) & (frames[e + ApngFrame.Height] == meta[PngMeta.Height]);
                    if (idat & !whole) err = (int)PngError.BadFrame;
                    if (err == 0)
                    {
                        int bytes = frames[e + ApngFrame.Bytes];
                        data[pieces * 3 + 0] = at + skip;
                        data[pieces * 3 + 1] = bytes;
                        data[pieces * 3 + 2] = length - skip;
                        frames[e + ApngFrame.Bytes] = bytes + length - skip;
                        frames[e + ApngFrame.PieceCount] = had + 1;
                        frames[e + ApngFrame.FromIdat] = idat ? 1 : 0;
                        pieces++;
                    }
                }
            }
            i++;
        }
        meta[PngMeta.FrameScanPos] = i;
        meta[PngMeta.FrameCount] = found;
        meta[PngMeta.FrameDataCount] = pieces;
        meta[PngMeta.FrameSequence] = sequence;
        meta[PngMeta.FrameError] = err;
    }

    // ------------------------------------------------------------------
    // Canvas
    // ------------------------------------------------------------------

    private static void ClearRectKernel(Index1D index, ArrayView<byte> picture, int stride, int left, int top, int width, int wide)
    {
        int y = index.X / width;
        int x = index.X - y * width;
        int o = ((top + y) * stride + left + x) * (4 + 4 * wide);
        picture[o + 0] = 0;
        picture[o + 1] = 0;
        picture[o + 2] = 0;
        picture[o + 3] = 0;
        if (wide != 0)
        {
            picture[o + 4] = 0;
            picture[o + 5] = 0;
            picture[o + 6] = 0;
            picture[o + 7] = 0;
        }
    }

    private static void CopyRectKernel(
        Index1D index, ArrayView<byte> from, ArrayView<byte> to, int fromStride, int fromLeft, int fromTop,
        int toStride, int toLeft, int toTop, int width, int wide)
    {
        int y = index.X / width;
        int x = index.X - y * width;
        int size = 4 + 4 * wide;
        int s = ((fromTop + y) * fromStride + fromLeft + x) * size;
        int o = ((toTop + y) * toStride + toLeft + x) * size;
        to[o + 0] = from[s + 0];
        to[o + 1] = from[s + 1];
        to[o + 2] = from[s + 2];
        to[o + 3] = from[s + 3];
        if (wide != 0)
        {
            to[o + 4] = from[s + 4];
            to[o + 5] = from[s + 5];
            to[o + 6] = from[s + 6];
            to[o + 7] = from[s + 7];
        }
    }

    /// <summary>Channel <paramref name="c"/> of pixel <paramref name="pixel"/>: a byte, or 16 bits little-endian.</summary>
    private static uint Sample(ArrayView<byte> picture, int pixel, int c, int wide)
    {
        uint v;
        if (wide != 0) v = (uint)(picture[pixel * 8 + c * 2] | (picture[pixel * 8 + c * 2 + 1] << 8));
        else v = picture[pixel * 4 + c];
        return v;
    }

    private static void Store(ArrayView<byte> picture, int pixel, int c, int wide, uint v)
    {
        if (wide != 0)
        {
            picture[pixel * 8 + c * 2] = (byte)(v & 0xFF);
            picture[pixel * 8 + c * 2 + 1] = (byte)(v >> 8);
        }
        else
        {
            picture[pixel * 4 + c] = (byte)v;
        }
    }

    /// <summary>
    /// (<paramref name="front"/> * u + <paramref name="back"/> * (a - u)) / a, a half rounded up, for 16-bit values, 0 &lt; u &lt;= a &lt;= 65535 * 65535. The product
    /// has 48 bits: it is back +/- d * u / a with d = |front - back|, and d * u / a is built from the bits of d, a remainder below a in 32 bits. Checked against
    /// exact integers for 570000 values (2026-12-23).
    /// </summary>
    private static uint Mix(uint front, uint back, uint u, uint a)
    {
        bool more = front >= back;
        uint d = more ? front - back : back - front;
        uint q = 0;
        uint r = 0;
        for (int bit = 15; bit >= 0; bit--)
        {
            uint room = a - r;
            q += q;
            if (r >= room)
            {
                r -= room;
                q++;
            }
            else
            {
                r += r;
            }
            if (((d >> bit) & 1u) != 0)
            {
                room = a - r;
                if (u >= room)
                {
                    r = u - room;
                    q++;
                }
                else
                {
                    r += u;
                }
            }
        }
        bool up = more ? r >= a - r : r > a - r;
        if (up) q++;
        return more ? back + q : back - q;
    }

    /// <summary>
    /// A frame's pixel over the canvas's: alpha = fa + (1 - fa) * ba, colour = (fc * fa + bc * (1 - fa) * ba) / alpha (PNG specification, alpha channel processing),
    /// both rounded to the nearest value. A transparent pixel leaves the canvas as it is.
    /// </summary>
    private static void OverKernel(Index1D index, ArrayView<byte> canvas, ArrayView<byte> frame, int stride, int left, int top, int width, int wide)
    {
        int i = index.X;
        int y = i / width;
        int x = i - y * width;
        int at = (top + y) * stride + left + x;
        uint max = wide != 0 ? 65535u : 255u;
        uint fa = Sample(frame, i, 3, wide);
        if (fa != 0)
        {
            uint ba = Sample(canvas, at, 3, wide);
            uint u = fa * max;
            uint a = u + (max - fa) * ba;
            for (int c = 0; c < 3; c++)
                Store(canvas, at, c, wide, Mix(Sample(frame, i, c, wide), Sample(canvas, at, c, wide), u, a));
            Store(canvas, at, 3, wide, (a + max / 2) / max);
        }
    }
}

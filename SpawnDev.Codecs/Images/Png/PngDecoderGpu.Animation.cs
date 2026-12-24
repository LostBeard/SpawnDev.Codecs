// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Animated PNG (PNG third edition, "APNG"). A frame is a rectangle of the picture with data of its own (the file's IDAT
// chunks for a first frame that is also the default image, fdAT chunks otherwise): it goes through the same stages as a
// whole picture, in its own size, and is then drawn on the canvas on the accelerator. The host reads the frame records
// (a few ints a frame) and launches.
//
// Every frame is delivered as the FULL CANVAS as it looks while the frame is displayed, like the WebP and GIF decoders.
// "Over" is the specification's formula, rounded to the nearest value, in 8 or 16 bits. (Pillow 12 pastes the frame with its
// alpha as the mask, which gives a translucent canvas other values; over an opaque one the two differ by rounding only.)

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Png;

public sealed partial class PngDecoderGpu
{
    private ApngKernels? _apng;
    private StageBuffer<int>? _frameTable, _frameData;
    private StageBuffer<byte>? _framePixels, _saved;

    private void DisposeAnimation()
    {
        _frameTable?.Dispose();
        _frameData?.Dispose();
        _framePixels?.Dispose();
        _saved?.Dispose();
    }

    private ApngKernels Apng => _apng ??= new ApngKernels(_accelerator);

    /// <summary>Compile and load the kernels of animations too (<see cref="WarmUpAsync"/> loads those of a picture), as one batch.</summary>
    public Task WarmUpAnimationAsync() => KernelLoadBatch.RunAsync(_accelerator, async () =>
    {
        await EnsureKernelsAsync();
        await Apng.EnsureKernelsAsync();
    });

    // ------------------------------------------------------------------
    // Frame list
    // ------------------------------------------------------------------

    /// <summary>The frames of a scanned file. A file that is not an animation has one, its picture.</summary>
    private sealed class FrameList
    {
        public required int[] Meta;
        public required Layout Picture;
        public required ImageFrameInfo[] Frames;
        /// <summary>The frame records (<see cref="ApngFrame"/>), null for a file that is not an animation.</summary>
        public int[]? Table;
        /// <summary>The facts of a displayed canvas.</summary>
        public required ImageInfo Canvas;
        /// <summary>Layouts by frame size: most frames of a file have few different ones.</summary>
        public readonly Dictionary<(int W, int H, PixelFormat Format), Layout> Layouts = new();

        public int Field(int frame, int field) => Table![frame * ApngFrame.Stride + field];

        public bool Whole(int k) => Frames[k].Width == Picture.Width && Frames[k].Height == Picture.Height;

        /// <summary>The frame's pixels replace what is there: "source", or a picture without any transparency.</summary>
        public bool Replaces(int k) => Frames[k].Blend == FrameBlend.Source || !Picture.HasAlpha;

        /// <summary>Nothing of the canvas before frame <paramref name="k"/> is left in it: it can be decoded into the canvas itself.</summary>
        public bool Key(int k) => Whole(k) && Replaces(k);

        /// <summary>What happens to a frame's rectangle; before the first frame there is nothing, so "previous" means "background" there (specification).</summary>
        public FrameDispose Disposal(int k) => k == 0 && Frames[k].Dispose == FrameDispose.Previous ? FrameDispose.Background : Frames[k].Dispose;

        /// <summary>The latest frame from which on the canvases of frames <paramref name="k"/> to <paramref name="last"/> can be made.</summary>
        public int StartFor(int k, int last)
        {
            // a frame that is disposed of to "previous" needs the canvas before it as soon as another one follows
            for (int j = k; j > 0; j--)
                if (Key(j) && (j == last || Disposal(j) != FrameDispose.Previous)) return j;
            return 0;
        }

        public Layout LayoutOf(int k, PixelFormat format)
        {
            var key = (Frames[k].Width, Frames[k].Height, format);
            if (!Layouts.TryGetValue(key, out var layout))
            {
                var m = (int[])Meta.Clone();
                m[PngMeta.Width] = key.Width;
                m[PngMeta.Height] = key.Height;
                Layouts[key] = layout = ComputeLayout(m, format);
            }
            return layout;
        }
    }

    private async Task<FrameList> ScanFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var meta = await ScanAsync(file, fileLength);
        var picture = ComputeLayout(meta, PixelFormat.Rgba8);
        var info = picture.ToInfo();
        int declared = picture.ApngFrames;
        if (declared <= 0)
        {
            CheckData(picture, picture.IdatTotal, "image data");
            return new FrameList
            {
                Meta = meta, Picture = picture, Canvas = info,
                Frames = new[] { new ImageFrameInfo(0, 0, 0, info.Width, info.Height, 0, FrameDispose.None, FrameBlend.Source) },
            };
        }

        if (meta[PngMeta.BadFrameCrcChunk] != 0)
            throw new ImageDecodeException(ImageFormat.Png, $"animation chunk #{meta[PngMeta.BadFrameCrcChunk]} has a bad CRC");
        int chunks = meta[PngMeta.ChunkCount];
        if (declared > chunks)
            throw new ImageDecodeException(ImageFormat.Png, $"the animation has {declared} frames, the file only {chunks} chunks");
        var table = (_frameTable ??= new StageBuffer<int>(_accelerator)).Ensure((long)declared * ApngFrame.Stride);
        var data = (_frameData ??= new StageBuffer<int>(_accelerator)).Ensure((long)chunks * 3);
        await Apng.EnsureKernelsAsync();
        await Apng.ScanFramesAsync(file, _chunkTable.View, chunks, table, data, _meta.View);
        await _accelerator.SynchronizeAsync();
        meta = await _meta.View.CopyToHostAsync();
        var error = (PngError)meta[PngMeta.FrameError];
        int found = meta[PngMeta.FrameCount];
        if (error != PngError.None)
            throw new ImageDecodeException(ImageFormat.Png, error == PngError.BadFrameOrder
                ? $"the animation's chunks are not in order (at frame {Math.Max(0, found - 1)})"
                : $"frame {Math.Max(0, found - 1)} of the animation is not valid");
        if (found < declared)
            throw new ImageDecodeException(ImageFormat.Png, $"the animation has {found} of its {declared} frames");

        int[] records = await table.SubView(0, (long)found * ApngFrame.Stride).CopyToHostAsync();
        var frames = new ImageFrameInfo[found];
        // Is every displayed canvas opaque? By rectangles: what no opaque frame has covered since the canvas was cleared is transparent.
        bool opaque = !picture.HasAlpha, covered = false;
        for (int k = 0; k < found; k++)
        {
            int e = k * ApngFrame.Stride;
            if (records[e + ApngFrame.Bytes] == 0)
                throw new ImageDecodeException(ImageFormat.Png, $"frame {k} of the animation has no data");
            int numerator = records[e + ApngFrame.DelayNumerator], denominator = records[e + ApngFrame.DelayDenominator];
            if (denominator == 0) denominator = 100;
            frames[k] = new ImageFrameInfo(
                k, records[e + ApngFrame.X], records[e + ApngFrame.Y], records[e + ApngFrame.Width], records[e + ApngFrame.Height],
                (numerator * 1000 + denominator / 2) / denominator,
                (FrameDispose)records[e + ApngFrame.Dispose], (FrameBlend)records[e + ApngFrame.Blend]);
            bool before = covered;
            covered |= frames[k].Width == picture.Width && frames[k].Height == picture.Height;
            opaque &= covered;
            if (frames[k].Dispose == FrameDispose.Background || (k == 0 && frames[k].Dispose == FrameDispose.Previous)) covered = false;
            else if (frames[k].Dispose == FrameDispose.Previous) covered = before;
        }
        var list = new FrameList { Meta = meta, Picture = picture, Table = records, Frames = frames, Canvas = info with { HasAlpha = !opaque } };
        for (int k = 0; k < found; k++) CheckData(list.LayoutOf(k, PixelFormat.Rgba8), list.Field(k, ApngFrame.Bytes), $"frame {k} of the animation");
        return list;
    }

    /// <summary>
    /// The frames of a PNG on the accelerator, as stored: rectangle, duration (rounded to a millisecond), disposal and blend of each. A file that is not an
    /// animation has one frame, its picture. The default image of an animation is its first frame only if the file says so. Metadata only.
    /// </summary>
    /// <exception cref="ImageDecodeException">The file or its list of frames is corrupt.</exception>
    public async Task<ImageFrameInfo[]> ReadFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
        => (await ScanFramesAsync(file, fileLength)).Frames;

    /// <summary>
    /// How often an animated PNG on the accelerator plays: 0 = forever, n = n times, -1 = the file is not an animation.
    /// </summary>
    public async Task<int> ReadLoopCountAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var meta = await ScanAsync(file, fileLength);
        return ComputeLayout(meta, PixelFormat.Rgba8).ApngFrames > 0 ? meta[PngMeta.ApngPlays] : -1;
    }

    // ------------------------------------------------------------------
    // Decode
    // ------------------------------------------------------------------

    private static void CheckCanvas(ArrayView1D<byte, Stride1D.Dense> canvas, ImageInfo info, PixelFormat format)
    {
        long bytes = info.GetPixelBufferSize(format);
        if (canvas.Length < bytes)
            throw new ArgumentException($"the output must hold {bytes} bytes for {info.Width}x{info.Height} {format}.", nameof(canvas));
    }

    private static void CheckFrame(FrameList list, int frameIndex)
    {
        if (frameIndex < 0 || frameIndex >= list.Frames.Length)
            throw new ArgumentOutOfRangeException(nameof(frameIndex), $"The file has {list.Frames.Length} frame(s).");
    }

    /// <summary>
    /// Decode frame <paramref name="frameIndex"/> of an animated PNG on the accelerator into a caller-owned view: the FULL CANVAS as it looks while that frame
    /// is displayed. The frames it is made of are decoded and drawn on the accelerator, from the last one that leaves nothing of those before it.
    /// A file that is not an animation has one frame.
    /// </summary>
    /// <param name="file">The PNG file bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="frameIndex">The frame, from 0 (see <see cref="ReadFramesAsync(ArrayView1D{byte, Stride1D.Dense}, int)"/>).</param>
    /// <param name="output">Receives the tightly packed pixels; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <returns>The facts about the image.</returns>
    /// <exception cref="ImageDecodeException">The file is corrupt, truncated or uses an unsupported feature.</exception>
    public async Task<ImageInfo> DecodeFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int frameIndex,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var list = await ScanFramesAsync(file, fileLength);
        Limits.CheckPixels("PNG picture", list.Canvas.Width, list.Canvas.Height);
        CheckFrame(list, frameIndex);
        CheckCanvas(output, list.Canvas, format);
        await DecodeFrameCoreAsync(file, list, frameIndex, output, format);
        return list.Canvas;
    }

    private async Task DecodeFrameCoreAsync(
        ArrayView1D<byte, Stride1D.Dense> file, FrameList list, int frameIndex, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format)
    {
        if (list.Table is null)
        {
            await DecodePictureAsync(file, list.LayoutOf(0, format), output);
            return;
        }
        int first = list.StartFor(frameIndex, frameIndex);
        EnsureFrameBuffers(list, first, frameIndex, format);
        for (int k = first; k <= frameIndex; k++) await DrawFrameAsync(file, list, k, first, frameIndex, output, format);
        await _accelerator.SynchronizeAsync();
    }

    /// <summary>
    /// Decode every frame of an animated PNG on the accelerator in one pass, the way a player does: the canvas is drawn once, frame after frame, into
    /// <paramref name="canvas"/>, and after each frame <paramref name="want"/> accepts, the work is synchronized and <paramref name="onFrame"/> is awaited
    /// while <paramref name="canvas"/> holds the FULL CANVAS as it looks while that frame is displayed: the same pixels as
    /// <see cref="DecodeFrameAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, ArrayView1D{byte, Stride1D.Dense}, PixelFormat)"/> gives. A file that is not
    /// an animation has one frame.
    /// </summary>
    /// <param name="file">The PNG file bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="canvas">The working canvas and the output: at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="onFrame">
    /// Called for each wanted frame, in order, with that frame's rectangle / duration / disposal / blend. Read the canvas (copy it, queue kernels on it) but do
    /// not write it: the next frame is drawn on it. Do not call this decoder from the callback.
    /// </param>
    /// <param name="want">
    /// Which frame indexes reach <paramref name="onFrame"/> (null: every frame); a pure predicate, it may be asked more than once per index. Frames after the
    /// last wanted one are not decoded, nor are those before the first that leave nothing in it.
    /// </param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <param name="cancellationToken">Checked before each frame.</param>
    /// <returns>The facts about the image.</returns>
    /// <exception cref="ImageDecodeException">The file is corrupt, truncated or uses an unsupported feature.</exception>
    public async Task<ImageInfo> DecodeFramesAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> canvas,
        Func<ImageFrameInfo, Task> onFrame, Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var list = await ScanFramesAsync(file, fileLength);
        Limits.CheckPixels("PNG picture", list.Canvas.Width, list.Canvas.Height);
        return await DecodeFramesCoreAsync(file, list, canvas, onFrame, want, format, cancellationToken);
    }

    private async Task<ImageInfo> DecodeFramesCoreAsync(
        ArrayView1D<byte, Stride1D.Dense> file, FrameList list, ArrayView1D<byte, Stride1D.Dense> canvas,
        Func<ImageFrameInfo, Task> onFrame, Func<int, bool>? want, PixelFormat format, CancellationToken cancellationToken)
    {
        CheckCanvas(canvas, list.Canvas, format);
        int firstWanted = 0, last = list.Frames.Length - 1;
        if (want is not null)
        {
            while (firstWanted <= last && !want(firstWanted)) firstWanted++;
            while (last >= firstWanted && !want(last)) last--;
            if (firstWanted > last) return list.Canvas;
        }
        if (list.Table is null)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await DecodeFrameCoreAsync(file, list, 0, canvas, format);
            await onFrame(list.Frames[0]);
            return list.Canvas;
        }
        int first = list.StartFor(firstWanted, last);
        EnsureFrameBuffers(list, first, last, format);
        for (int k = first; k <= last; k++)
        {
            cancellationToken.ThrowIfCancellationRequested();
            await DrawFrameAsync(file, list, k, first, last, canvas, format);
            if (k >= firstWanted && (want is null || want(k)))
            {
                await _accelerator.SynchronizeAsync();
                await onFrame(list.Frames[k]);
            }
        }
        return list.Canvas;
    }

    /// <summary>Size the working buffers once for all frames that will be drawn: none grows while launches that use it are queued.</summary>
    private void EnsureFrameBuffers(FrameList list, int first, int last, PixelFormat format)
    {
        long raw = 0, pixels = 0, saved = 0;
        int bytes = 0;
        for (int k = first; k <= last; k++)
        {
            raw = Math.Max(raw, list.LayoutOf(k, format).RawSize);
            bytes = Math.Max(bytes, list.Field(k, ApngFrame.Bytes));
            long area = (long)list.Frames[k].Width * list.Frames[k].Height * ImageInfo.BytesPerPixel(format);
            if (!list.Key(k)) pixels = Math.Max(pixels, area);
            if (k < last && list.Disposal(k) == FrameDispose.Previous) saved = Math.Max(saved, area);
        }
        _raw.Ensure(raw);
        _zlib.Ensure(bytes);
        (_framePixels ??= new StageBuffer<byte>(_accelerator)).Ensure(pixels);
        (_saved ??= new StageBuffer<byte>(_accelerator)).Ensure(saved);
    }

    /// <summary>
    /// From the canvas as frame k-1 was displayed (nothing, for <paramref name="first"/>) to the canvas while frame <paramref name="k"/> is: dispose of k-1,
    /// decode k, draw it. The frame's data are checked when this returns; the drawing is left queued.
    /// </summary>
    private async Task DrawFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> file, FrameList list, int k, int first, int last,
        ArrayView1D<byte, Stride1D.Dense> canvas, PixelFormat format)
    {
        int stride = list.Picture.Width;
        bool wide = format == PixelFormat.Rgba16;
        bool key = list.Key(k);
        if (k == first)
        {
            if (!key) Apng.ClearRect(canvas, stride, 0, 0, stride, list.Picture.Height, wide);
        }
        else if (!key || (k < last && list.Disposal(k) == FrameDispose.Previous))
        {
            var p = list.Frames[k - 1];
            var disposal = list.Disposal(k - 1);
            if (disposal == FrameDispose.Background) Apng.ClearRect(canvas, stride, p.X, p.Y, p.Width, p.Height, wide);
            else if (disposal == FrameDispose.Previous) Apng.CopyRect(_saved!.View, p.Width, 0, 0, canvas, stride, p.X, p.Y, p.Width, p.Height, wide);
        }

        var f = list.Frames[k];
        if (k < last && list.Disposal(k) == FrameDispose.Previous)
            Apng.CopyRect(canvas, stride, f.X, f.Y, _saved!.View, f.Width, 0, 0, f.Width, f.Height, wide);

        await RunPipelineAsync(file, list.LayoutOf(k, format), _frameData!.View, list.Field(k, ApngFrame.FirstPiece), list.Field(k, ApngFrame.PieceCount),
            list.Field(k, ApngFrame.Bytes), key ? canvas : _framePixels!.View, $"frame {k}'s data");
        if (key) return;
        if (list.Replaces(k)) Apng.CopyRect(_framePixels!.View, f.Width, 0, 0, canvas, stride, f.X, f.Y, f.Width, f.Height, wide);
        else Apng.Over(canvas, stride, f.X, f.Y, _framePixels!.View, f.Width, f.Height, wide);
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>The frames of a managed PNG file.</summary>
    public async Task<ImageFrameInfo[]> ReadFramesAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadFramesAsync(_stageIn.View, file.Length);
    }

    /// <summary>How often a managed PNG file plays: 0 = forever, n = n times, -1 = the file is not an animation.</summary>
    public async Task<int> ReadLoopCountAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadLoopCountAsync(_stageIn.View, file.Length);
    }

    private async Task<ImageInfo> DecodeFrameToStageAsync(int fileLength, int frameIndex, PixelFormat format)
    {
        var list = await ScanFramesAsync(_stageIn.View, fileLength);
        Limits.CheckPixels("PNG picture", list.Canvas.Width, list.Canvas.Height);
        CheckFrame(list, frameIndex);
        _stageOut.Ensure(list.Canvas.GetPixelBufferSize(format));
        await DecodeFrameCoreAsync(_stageIn.View, list, frameIndex, _stageOut.View, format);
        return list.Canvas;
    }

    /// <summary>Decode frame <paramref name="frameIndex"/> of a managed PNG file (the full canvas as displayed).</summary>
    public async Task<DecodedImage> DecodeFrameAsync(ReadOnlyMemory<byte> file, int frameIndex, PixelFormat format = PixelFormat.Rgba8)
    {
        StageManaged(file);
        var info = await DecodeFrameToStageAsync(file.Length, frameIndex, format);
        var pixels = await DeviceTransfer.DownloadAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImage(info, pixels, format);
    }

    /// <summary>
    /// Decode the frames of a managed PNG file in one pass (see
    /// <see cref="DecodeFramesAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, Func{ImageFrameInfo, Task}, Func{int, bool}?, PixelFormat, CancellationToken)"/>):
    /// each wanted frame's full canvas comes to <paramref name="onFrame"/> as a managed array (one readback per wanted frame). In a browser prefer the
    /// <see cref="TypedArray"/> overload.
    /// </summary>
    public async Task<ImageInfo> DecodeFramesAsync(
        ReadOnlyMemory<byte> file, Func<ImageFrameInfo, DecodedImage, Task> onFrame,
        Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        StageManaged(file);
        var list = await ScanFramesAsync(_stageIn.View, file.Length);
        Limits.CheckPixels("PNG picture", list.Canvas.Width, list.Canvas.Height);
        long bytes = list.Canvas.GetPixelBufferSize(format);
        _stageOut.Ensure(bytes);
        return await DecodeFramesCoreAsync(_stageIn.View, list, _stageOut.View, async frame =>
        {
            var pixels = await DeviceTransfer.DownloadAsync(_stageOut.View, bytes);
            await onFrame(frame, new DecodedImage(list.Canvas, pixels, format));
        }, want, format, cancellationToken);
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>The frames of a PNG held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageFrameInfo[]> ReadFramesAsync(TypedArray file)
    {
        int length = StageTyped(file);
        return await ReadFramesAsync(_stageIn.View, length);
    }

    /// <summary>How often a PNG held in a JS typed array plays: 0 = forever, n = n times, -1 = the file is not an animation (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<int> ReadLoopCountAsync(TypedArray file)
    {
        int length = StageTyped(file);
        return await ReadLoopCountAsync(_stageIn.View, length);
    }

    /// <summary>
    /// Decode frame <paramref name="frameIndex"/> (the full canvas as displayed) of a PNG held in a JS typed array (browser accelerators only). The pixels come
    /// back as a JS <see cref="Uint8Array"/>; the caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeFrameAsync(TypedArray file, int frameIndex, PixelFormat format = PixelFormat.Rgba8)
    {
        int length = StageTyped(file);
        var info = await DecodeFrameToStageAsync(length, frameIndex, format);
        var pixels = await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImageJS(info, pixels, format);
    }

    /// <summary>
    /// Decode the frames of a PNG held in a JS typed array in one pass (browser accelerators only; see
    /// <see cref="DecodeFramesAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, Func{ImageFrameInfo, Task}, Func{int, bool}?, PixelFormat, CancellationToken)"/>).
    /// Each wanted frame's full canvas comes to <paramref name="onFrame"/> as a JS <see cref="Uint8Array"/>; none of it enters the .NET heap. The callback owns
    /// (disposes) each <see cref="DecodedImageJS"/>.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> DecodeFramesAsync(
        TypedArray file, Func<ImageFrameInfo, DecodedImageJS, Task> onFrame,
        Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        int length = StageTyped(file);
        var list = await ScanFramesAsync(_stageIn.View, length);
        Limits.CheckPixels("PNG picture", list.Canvas.Width, list.Canvas.Height);
        long bytes = list.Canvas.GetPixelBufferSize(format);
        _stageOut.Ensure(bytes);
        return await DecodeFramesCoreAsync(_stageIn.View, list, _stageOut.View, async frame =>
        {
            var pixels = await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, bytes);
            await onFrame(frame, new DecodedImageJS(list.Canvas, pixels, format));
        }, want, format, cancellationToken);
    }
}

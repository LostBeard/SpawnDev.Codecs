// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Animated PNG (PNG third edition, "APNG"): the pictures of an animation go through the same stages as a single one, one
// after the other, and the host writes the small chunks between them (acTL, one fcTL per frame). The first picture's data
// are IDAT chunks, so every program that reads PNG shows it; the others' are fdAT chunks. All pictures of a file have one
// colour type: the smallest that holds every one of them.
//
// By default the pictures given are the frames as they are shown, and of each only the rectangle that differs from the one
// before is written (as Pillow does, whose files ComfyUI saves): it replaces what was there, so no pixel depends on how a
// program blends. Frames that do not differ keep their place in the animation as one pixel.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Png;

public sealed partial class PngEncoderGpu
{
    private const int AnimationControlBytes = 12 + 8, FrameControlBytes = 12 + 26;

    private StageBuffer<int>? _boxes;

    /// <summary>
    /// Upper bound of the encoded size of an animation of <paramref name="pictureCount"/> pictures: what the output view of
    /// <see cref="EncodeAnimationAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, int, ArrayView1D{byte, Stride1D.Dense}, PngEncodeOptions?)"/> must hold. (The other
    /// overloads take the pictures' data off the accelerator one by one and need room for one.)
    /// </summary>
    public static long GetMaxEncodedSize(int width, int height, int pictureCount, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        if (pictureCount <= 0) throw new ArgumentOutOfRangeException(nameof(pictureCount));
        // a still picture, and for each picture the frame control and the sequence numbers of its chunks
        long picture = GetMaxEncodedSize(width, height, options);
        long filtered = MaxFilteredLength(width, height, options);
        long blocks = DeflateBlockRunner.BlocksFor((int)Math.Min(filtered, int.MaxValue), options.BlockSize);
        return AnimationControlBytes + pictureCount * (picture + FrameControlBytes + blocks * PngEncodeKernels.SequenceBytes);
    }

    private static void CheckAnimation(int width, int height, int pictureCount, long available, PngEncodeOptions o)
    {
        CheckPicture(width, height, o);
        int frames = pictureCount - (o.SeparateDefaultImage ? 1 : 0);
        if (frames < 1) throw new ArgumentOutOfRangeException(nameof(pictureCount), o.SeparateDefaultImage ? "A default image and at least one frame." : "At least one frame.");
        long need = (long)width * height * InputBytes(o) * pictureCount;
        if (available < need) throw new ArgumentException($"rgba must hold {need} bytes for {pictureCount} picture(s) of {width}x{height}.", "rgbaFrames");
        if (o.LoopCount < 0) throw new ArgumentOutOfRangeException(nameof(o), "LoopCount must not be negative.");
        if (o.FrameDelaysMs is null && (o.FrameDelayMs < 0 || o.FrameDelayMs > 655350)) throw new ArgumentOutOfRangeException(nameof(o), "FrameDelayMs must be 0..655350.");
        if (o.FrameDelaysMs is { } delays)
        {
            if (delays.Count != frames) throw new ArgumentException($"FrameDelaysMs has {delays.Count} entries for {frames} frame(s).", nameof(o));
            foreach (int d in delays) if (d < 0 || d > 655350) throw new ArgumentOutOfRangeException(nameof(o), "Frame delays must be 0..655350 ms.");
        }
        if (o.FrameDisposals is { } disposals)
        {
            if (disposals.Count != frames) throw new ArgumentException($"FrameDisposals has {disposals.Count} entries for {frames} frame(s).", nameof(o));
            foreach (var d in disposals) if (!Enum.IsDefined(d)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown frame disposal.");
        }
        if (o.FrameBlends is { } blends)
        {
            if (blends.Count != frames) throw new ArgumentException($"FrameBlends has {blends.Count} entries for {frames} frame(s).", nameof(o));
            foreach (var b in blends) if (!Enum.IsDefined(b)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown frame blend.");
        }
    }

    /// <summary>
    /// Encode <paramref name="pictureCount"/> pictures of the same size, stored back to back on the accelerator, as an animated PNG written to
    /// <paramref name="output"/> (at least <see cref="GetMaxEncodedSize(int, int, int, PngEncodeOptions?)"/> bytes). Returns the file's length.
    /// </summary>
    /// <param name="rgbaFrames">The pictures, tightly packed, in <see cref="PngEncodeOptions.InputFormat"/>.</param>
    /// <param name="width">Picture width.</param>
    /// <param name="height">Picture height.</param>
    /// <param name="pictureCount">Frames, plus one for a <see cref="PngEncodeOptions.SeparateDefaultImage"/>.</param>
    /// <param name="output">Receives the file.</param>
    /// <param name="options">Compression, delays, repetitions, disposal and blend; defaults when null.</param>
    public async Task<int> EncodeAnimationAsync(
        ArrayView1D<byte, Stride1D.Dense> rgbaFrames, int width, int height, int pictureCount,
        ArrayView1D<byte, Stride1D.Dense> output, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        CheckAnimation(width, height, pictureCount, rgbaFrames.Length, options);
        long maxOut = GetMaxEncodedSize(width, height, pictureCount, options);
        if (maxOut > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(pictureCount), "The encoded animation could exceed 2 GB: use an overload that returns the file.");
        if (output.Length < maxOut) throw new ArgumentException($"output must hold {maxOut} bytes.", nameof(output));
        return await EncodePicturesAsync(rgbaFrames, width, height, pictureCount, output, options, null);
    }

    /// <summary>
    /// The pictures one after the other into <paramref name="output"/>; returns the file's length. With <paramref name="onPart"/> every picture's part of the file
    /// starts at the output's beginning and the callback takes its bytes away before the next one is made.
    /// </summary>
    private async Task<int> EncodePicturesAsync(
        ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, ArrayView1D<byte, Stride1D.Dense> output, PngEncodeOptions o, Func<int, Task>? onPart)
    {
        await _kernels.EnsureKernelsAsync();
        (pictures, o, int[]? palette) = await ReduceAsync(pictures, width, height, count, o);
        int inBpp = InputBytes(o);
        long bytes = (long)width * height * inBpp;
        int apart = o.SeparateDefaultImage ? 1 : 0;
        bool drawn = o.FrameDisposals is not null || o.FrameBlends is not null;
        var type = await ChooseTypeAsync(pictures, width, height, count, o, palette);
        if (!IsPlain(type, o)) await Samples.EnsureKernelsAsync();
        var rects = drawn ? null : await ChangedRectsAsync(pictures, width, height, count, apart, inBpp);

        int start = 0, sequence = 0;
        for (int k = 0; k < count; k++)
        {
            var (x, y, w, h) = rects is null ? (0, 0, width, height) : rects[k];
            var header = new List<byte>();
            if (k == 0) header.AddRange(PngChunkWriter.BuildHeader(width, height, type, o, count - apart));
            int frame = k - apart;
            if (frame >= 0)
                header.AddRange(PngChunkWriter.FrameControl(sequence++, w, h, x, y, o.FrameDelaysMs?[frame] ?? o.FrameDelayMs,
                    o.FrameDisposals?[frame] ?? FrameDispose.None, o.FrameBlends?[frame] ?? FrameBlend.Source));
            var (view, first) = PicturesFrom(pictures, k, 1, bytes, inBpp);
            int end = await EncodePictureAsync(view, first + y * width + x, width, w, h, type, o, header.ToArray(), output, start,
                k == 0 ? -1 : sequence, last: k == count - 1);
            if (k > 0)
            {
                PassesOf(w, h, type.BitsPerPixel, o.Interlaced, out long filtered);
                sequence += DeflateBlockRunner.BlocksFor((int)filtered, o.BlockSize);
            }
            if (onPart is null) start = end;
            else await onPart(end);
        }
        return start;
    }

    /// <summary>Of each picture the rectangle that differs from the one before it: all of the default image and of the first frame, one pixel if nothing differs.</summary>
    private async Task<(int X, int Y, int W, int H)[]> ChangedRectsAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, int apart, int inBpp)
    {
        var rects = new (int X, int Y, int W, int H)[count];
        System.Array.Fill(rects, (0, 0, width, height));
        long bytes = (long)width * height * inBpp;
        int from = apart + 1;
        if (count <= from || 2 * bytes + 256 > int.MaxValue) return rects;   // (the kernel counts the bytes of two pictures in an int)
        await _kernels.EnsureAnimationKernelsAsync();
        var init = new int[count * 4];
        for (int i = 0; i < init.Length; i++) init[i] = (i & 2) == 0 ? int.MaxValue : -1;
        var boxes = (_boxes ??= new StageBuffer<int>(_accelerator)).Ensure(init.Length).SubView(0, init.Length);
        boxes.CopyFromCPU(ref init[0], init.Length);
        for (int k = from; k < count; k++)
        {
            var (view, first) = PicturesFrom(pictures, k - 1, 2, bytes, inBpp);
            _kernels.Changed(view, boxes, first, width * height, width, inBpp, k * 4);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        int[] b = await boxes.CopyToHostAsync();
        for (int k = from; k < count; k++)
            rects[k] = b[k * 4 + 2] < 0 ? (0, 0, 1, 1) : (b[k * 4], b[k * 4 + 1], b[k * 4 + 2] - b[k * 4] + 1, b[k * 4 + 3] - b[k * 4 + 1] + 1);
        return rects;
    }

    // ------------------------------------------------------------------
    // Managed / TypedArray overloads
    // ------------------------------------------------------------------

    /// <summary>Encode managed pictures (back to back, <see cref="PngEncodeOptions.InputFormat"/>) as an animated PNG.</summary>
    public async Task<byte[]> EncodeAnimationAsync(ReadOnlyMemory<byte> rgbaFrames, int width, int height, int pictureCount, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        CheckAnimation(width, height, pictureCount, rgbaFrames.Length, options);
        int need = checked(width * height * InputBytes(options) * pictureCount);
        _stageIn.Ensure(need);
        DeviceTransfer.Upload(_stageIn.View, rgbaFrames.Span.Slice(0, need));
        _stageOut.Ensure(GetMaxEncodedSize(width, height, 1, options));
        var parts = new List<byte[]>();
        await EncodePicturesAsync(_stageIn.View, width, height, pictureCount, _stageOut.View, options,
            async length => parts.Add(await DeviceTransfer.DownloadAsync(_stageOut.View, length)));
        var file = new byte[parts.Sum(p => (long)p.Length)];
        long at = 0;
        foreach (var part in parts)
        {
            part.CopyTo(file, at);
            at += part.Length;
        }
        return file;
    }

    /// <summary>
    /// Encode pictures held in a JS typed array (back to back, <see cref="PngEncodeOptions.InputFormat"/>) as an animated PNG (browser accelerators only); returns the
    /// file as a JS <see cref="Uint8Array"/>, which the caller disposes.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAnimationAsync(TypedArray rgbaFrames, int width, int height, int pictureCount, PngEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgbaFrames);
        options ??= new PngEncodeOptions();
        CheckAnimation(width, height, pictureCount, rgbaFrames.ByteLength, options);
        _stageIn.Ensure(rgbaFrames.ByteLength);
        DeviceTransfer.Upload(_stageIn.View, rgbaFrames);
        _stageOut.Ensure(GetMaxEncodedSize(width, height, 1, options));
        var parts = new List<Uint8Array>();
        try
        {
            long total = 0;
            await EncodePicturesAsync(_stageIn.View, width, height, pictureCount, _stageOut.View, options, async length =>
            {
                parts.Add(await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length));
                total += length;
            });
            var file = new Uint8Array(total);
            long at = 0;
            foreach (var part in parts)
            {
                file.Set(part, at);
                at += part.ByteLength;
            }
            return file;
        }
        finally
        {
            foreach (var part in parts) part.Dispose();
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One entry point for "decode whatever image file this is": the format is sniffed from the first bytes and the
// call is forwarded to the format's decoder (created lazily, so a consumer that only ever sees PNGs never
// compiles the JPEG kernels). Same three-overload shape as every codec in this library.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.Codecs.Images.Gif;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Psd;
using SpawnDev.Codecs.Images.WebP;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images;

/// <summary>Decodes any supported image format on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance.</remarks>
public sealed class ImageDecoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private PngDecoderGpu? _png;
    private JpegDecoderGpu? _jpeg;
    private GifDecoderGpu? _gif;
    private BmpDecoderGpu? _bmp;
    private WebPDecoderGpu? _webp;
    private AvifDecoderGpu? _avif;
    private PsdDecoderGpu? _psd;
    private readonly StageBuffer<byte> _stageIn;

    /// <summary>Create a decoder; format decoders are compiled on first use.</summary>
    public ImageDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _stageIn = new StageBuffer<byte>(accelerator);
    }

    private DecodeLimits _limits = DecodeLimits.Default;

    /// <summary>
    /// How large a picture may be, for the decoders of all formats: files above it are refused with a <see cref="DecodeLimitException"/> before memory is taken for them; the facts about them stay
    /// readable. Setting it sets the property of each decoder here (<see cref="Png"/> and the others), which can be set alone too.
    /// </summary>
    public DecodeLimits Limits
    {
        get => _limits;
        set
        {
            _limits = value ?? throw new ArgumentNullException(nameof(value));
            if (_png != null) _png.Limits = value;
            if (_jpeg != null) _jpeg.Limits = value;
            if (_gif != null) _gif.Limits = value;
            if (_bmp != null) _bmp.Limits = value;
            if (_webp != null) _webp.Limits = value;
            if (_avif != null) _avif.Limits = value;
            if (_psd != null) _psd.Limits = value;
        }
    }

    /// <summary>The format of a file from its first bytes (at least <see cref="ImageFormatDetector.SniffLength"/> if the file is that long).</summary>
    public static ImageFormat Detect(ReadOnlySpan<byte> head) => ImageFormatDetector.Detect(head);

    /// <summary>The PNG decoder (compiled on first access) for PNG-specific calls such as text chunks.</summary>
    public PngDecoderGpu Png => _png ??= new PngDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>The JPEG decoder (compiled on first access) for JPEG-specific calls such as <see cref="JpegDecodeOptions"/>.</summary>
    public JpegDecoderGpu Jpeg => _jpeg ??= new JpegDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>The GIF decoder (compiled on first access) for GIF-specific calls such as frames and the loop count.</summary>
    public GifDecoderGpu Gif => _gif ??= new GifDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>The BMP decoder (compiled on first access).</summary>
    public BmpDecoderGpu Bmp => _bmp ??= new BmpDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>The WebP decoder (compiled on first access) for WebP-specific calls such as frames, metadata and the alpha plane.</summary>
    public WebPDecoderGpu WebP => _webp ??= new WebPDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>
    /// The AVIF decoder (compiled on first access) for AVIF-specific calls such as metadata and <see cref="AvifDecodeOptions"/>. It holds AV1 decoders, whose kernels
    /// take long to build the first time, above all in browsers: <see cref="AvifDecoderGpu.WarmUpAsync"/> does it early.
    /// </summary>
    public AvifDecoderGpu Avif => _avif ??= new AvifDecoderGpu(_accelerator) { Limits = _limits };

    /// <summary>The PSD decoder (compiled on first access) for PSD-specific calls: layers, masks, channels and metadata. The calls here give a file's merged picture.</summary>
    public PsdDecoderGpu Psd => _psd ??= new PsdDecoderGpu(_accelerator) { Limits = _limits };

    private static Exception NotSupported(ImageFormat format) => format == ImageFormat.Unknown
        ? new ImageDecodeException(ImageFormat.Unknown, "unrecognised image format")
        : new NotSupportedException($"Decoding {format} is not available in this build yet.");

    // JPEG, BMP and PSD files are one frame.
    private static ImageFrameInfo StillFrame(ImageInfo info) => new(0, 0, 0, info.Width, info.Height, 0, FrameDispose.None, FrameBlend.Source);

    private static void RequireFirstFrame(int frameIndex)
    {
        if (frameIndex != 0) throw new ArgumentOutOfRangeException(nameof(frameIndex), "The file has 1 frame.");
    }

    // The formats count differently: a GIF says how often it repeats after the first time (and nothing if it plays once), PNG and WebP how often it plays.
    private static int GifPlays(int loopCount) => loopCount < 0 ? 1 : loopCount == 0 ? 0 : loopCount + 1;
    private static int PngPlays(int loopCount) => loopCount < 0 ? 1 : loopCount;
    // (a sequence that does not say it plays without end, as browsers have it)
    private static int AvifPlays(AvifFileInfo file, int loopCount) => file.IsSequence ? Math.Max(loopCount, 0) : 1;
    private static int WebPPlays(WebPFileInfo file) => file.Info.FrameCount == 1 ? 1 : file.LoopCount;

    // ------------------------------------------------------------------
    // ArrayView1D overloads
    // ------------------------------------------------------------------

    private async Task<ImageFormat> DetectOnDeviceAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        int n = Math.Min(fileLength, ImageFormatDetector.SniffLength);
        if (n <= 0) throw new ArgumentOutOfRangeException(nameof(fileLength));
        byte[] head = await DeviceTransfer.DownloadAsync(file, n);   // a few bytes of header: metadata
        return ImageFormatDetector.Detect(head);
    }

    /// <summary>Read the facts about an image file that is on the accelerator (no pixels are decoded).</summary>
    public async Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var format = await DetectOnDeviceAsync(file, fileLength);
        switch (format)
        {
            case ImageFormat.Png: return await Png.ReadInfoAsync(file, fileLength);
            case ImageFormat.Jpeg: return await Jpeg.ReadInfoAsync(file, fileLength);
            case ImageFormat.Gif: return await Gif.ReadInfoAsync(file, fileLength);
            case ImageFormat.Bmp: return await Bmp.ReadInfoAsync(file, fileLength);
            case ImageFormat.WebP: return await WebP.ReadInfoAsync(file, fileLength);
            case ImageFormat.Avif: return await Avif.ReadInfoAsync(file, fileLength);
            case ImageFormat.Psd: return await Psd.ReadInfoAsync(file, fileLength);
            default: throw NotSupported(format);
        }
    }

    /// <summary>Decode an image file that is already on the accelerator into a caller-owned pixel view.</summary>
    public async Task<ImageInfo> DecodeAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var detected = await DetectOnDeviceAsync(file, fileLength);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Jpeg: return await Jpeg.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Gif: return await Gif.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Bmp: return await Bmp.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.WebP: return await WebP.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Avif: return await Avif.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Psd: return await Psd.DecodeAsync(file, fileLength, output, format);
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// The frames of an image file that is on the accelerator: rectangle, duration, disposal and blending of each. An animated GIF, PNG, WebP or AVIF has several,
    /// anything else one that covers the picture.
    /// </summary>
    public async Task<ImageFrameInfo[]> ReadFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var detected = await DetectOnDeviceAsync(file, fileLength);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.ReadFramesAsync(file, fileLength);
            case ImageFormat.Gif: return await Gif.ReadFramesAsync(file, fileLength);
            case ImageFormat.WebP: return await WebP.ReadFramesAsync(file, fileLength);
            case ImageFormat.Avif: return await Avif.ReadFramesAsync(file, fileLength);
            case ImageFormat.Jpeg: return new[] { StillFrame(await Jpeg.ReadInfoAsync(file, fileLength)) };
            case ImageFormat.Bmp: return new[] { StillFrame(await Bmp.ReadInfoAsync(file, fileLength)) };
            case ImageFormat.Psd: return new[] { StillFrame(await Psd.ReadInfoAsync(file, fileLength)) };
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// How often an animation plays: 0 = without end, 1 = once (and for a still image). The same meaning for every format, although a GIF counts only its repeats.
    /// </summary>
    public async Task<int> ReadPlayCountAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var detected = await DetectOnDeviceAsync(file, fileLength);
        switch (detected)
        {
            case ImageFormat.Png: return PngPlays(await Png.ReadLoopCountAsync(file, fileLength));
            case ImageFormat.Gif: return GifPlays(await Gif.ReadLoopCountAsync(file, fileLength));
            case ImageFormat.WebP: return WebPPlays(await WebP.ReadFileInfoAsync(file, fileLength));
            case ImageFormat.Avif: return AvifPlays(await Avif.ReadFileInfoAsync(file, fileLength), await Avif.ReadLoopCountAsync(file, fileLength));
            case ImageFormat.Jpeg or ImageFormat.Bmp or ImageFormat.Psd: return 1;
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// Decode frame <paramref name="frameIndex"/> of an image file that is on the accelerator into a caller-owned pixel view: the full canvas as it looks while that
    /// frame is displayed. For several frames <see cref="DecodeFramesAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, Func{ImageFrameInfo, Task}, Func{int, bool}?, PixelFormat, CancellationToken)"/>
    /// does less work.
    /// </summary>
    public async Task<ImageInfo> DecodeFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int frameIndex,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var detected = await DetectOnDeviceAsync(file, fileLength);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFrameAsync(file, fileLength, frameIndex, output, format);
            case ImageFormat.Gif: return await Gif.DecodeFrameAsync(file, fileLength, frameIndex, output, format);
            case ImageFormat.WebP: return await WebP.DecodeFrameAsync(file, fileLength, frameIndex, output, format);
            case ImageFormat.Avif: return await Avif.DecodeFrameAsync(file, fileLength, frameIndex, output, format);
            case ImageFormat.Jpeg: RequireFirstFrame(frameIndex); return await Jpeg.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Bmp: RequireFirstFrame(frameIndex); return await Bmp.DecodeAsync(file, fileLength, output, format);
            case ImageFormat.Psd: RequireFirstFrame(frameIndex); return await Psd.DecodeAsync(file, fileLength, output, format);
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// Decode the frames of an image file that is on the accelerator in one pass, as a player does: <paramref name="onFrame"/> is awaited for each frame that
    /// <paramref name="want"/> accepts (null: every frame), in order, while <paramref name="canvas"/> holds the full canvas as it looks while that frame is
    /// displayed. A still image is one frame.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="canvas">The working canvas and the output: at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="onFrame">Reads the canvas (copies it, queues kernels on it) but does not write it, and does not call this decoder.</param>
    /// <param name="want">Which frame indexes are wanted; a pure predicate, it may be asked more than once per index. Nothing after the last wanted frame is decoded.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <param name="cancellationToken">Checked before each frame.</param>
    /// <returns>The facts about the image.</returns>
    public async Task<ImageInfo> DecodeFramesAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> canvas,
        Func<ImageFrameInfo, Task> onFrame, Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8,
        CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var detected = await DetectOnDeviceAsync(file, fileLength);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFramesAsync(file, fileLength, canvas, onFrame, want, format, cancellationToken);
            case ImageFormat.Gif: return await Gif.DecodeFramesAsync(file, fileLength, canvas, onFrame, want, format, cancellationToken);
            case ImageFormat.WebP: return await WebP.DecodeFramesAsync(file, fileLength, canvas, onFrame, want, format, cancellationToken);
            case ImageFormat.Avif: return await Avif.DecodeFramesAsync(file, fileLength, canvas, onFrame, want, format, null, cancellationToken);
            case ImageFormat.Jpeg or ImageFormat.Bmp or ImageFormat.Psd: break;
            default: throw NotSupported(detected);
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (want is not null && !want(0)) return await ReadInfoAsync(file, fileLength);
        var info = await DecodeAsync(file, fileLength, canvas, format);
        await onFrame(StillFrame(info));
        return info;
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    private void StageManaged(ReadOnlyMemory<byte> file)
    {
        if (file.IsEmpty) throw new ArgumentException("File is empty.", nameof(file));
        _stageIn.Ensure(file.Length);
        DeviceTransfer.Upload(_stageIn.View, file.Span);
    }

    /// <summary>Read the facts about a managed image file.</summary>
    public async Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file)
    {
        var format = ImageFormatDetector.Detect(file.Span.Slice(0, Math.Min(file.Length, ImageFormatDetector.SniffLength)));
        switch (format)
        {
            case ImageFormat.Png: return await Png.ReadInfoAsync(file);
            case ImageFormat.Jpeg: return await Jpeg.ReadInfoAsync(file);
            case ImageFormat.Gif: return await Gif.ReadInfoAsync(file);
            case ImageFormat.Bmp: return await Bmp.ReadInfoAsync(file);
            case ImageFormat.WebP: return await WebP.ReadInfoAsync(file);
            case ImageFormat.Avif: return await Avif.ReadInfoAsync(file);
            case ImageFormat.Psd: return await Psd.ReadInfoAsync(file);
            default: throw NotSupported(format);
        }
    }

    /// <summary>Decode a managed image file; returns the pixels as a managed array (a terminal CPU sink).</summary>
    public async Task<DecodedImage> DecodeAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8)
    {
        var detected = ImageFormatDetector.Detect(file.Span.Slice(0, Math.Min(file.Length, ImageFormatDetector.SniffLength)));
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeAsync(file, format);
            case ImageFormat.Jpeg: return await Jpeg.DecodeAsync(file, format);
            case ImageFormat.Gif: return await Gif.DecodeAsync(file, format);
            case ImageFormat.Bmp: return await Bmp.DecodeAsync(file, format);
            case ImageFormat.WebP: return await WebP.DecodeAsync(file, format);
            case ImageFormat.Avif: return await Avif.DecodeAsync(file, format);
            case ImageFormat.Psd: return await Psd.DecodeAsync(file, format);
            default: throw NotSupported(detected);
        }
    }

    private static ImageFormat DetectManaged(ReadOnlyMemory<byte> file)
        => ImageFormatDetector.Detect(file.Span.Slice(0, Math.Min(file.Length, ImageFormatDetector.SniffLength)));

    /// <summary>The frames of a managed image file (one for a still image).</summary>
    public async Task<ImageFrameInfo[]> ReadFramesAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadFramesAsync(_stageIn.View, file.Length);
    }

    /// <summary>How often a managed image file plays: 0 = without end, 1 = once (and for a still image).</summary>
    public async Task<int> ReadPlayCountAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadPlayCountAsync(_stageIn.View, file.Length);
    }

    /// <summary>Decode frame <paramref name="frameIndex"/> of a managed image file: the full canvas as displayed, as a managed array.</summary>
    public async Task<DecodedImage> DecodeFrameAsync(ReadOnlyMemory<byte> file, int frameIndex, PixelFormat format = PixelFormat.Rgba8)
    {
        var detected = DetectManaged(file);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Gif: return await Gif.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.WebP: return await WebP.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Avif: return await Avif.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Jpeg: RequireFirstFrame(frameIndex); return await Jpeg.DecodeAsync(file, format);
            case ImageFormat.Bmp: RequireFirstFrame(frameIndex); return await Bmp.DecodeAsync(file, format);
            case ImageFormat.Psd: RequireFirstFrame(frameIndex); return await Psd.DecodeAsync(file, format);
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// Decode the frames of a managed image file in one pass: each wanted frame's full canvas comes to <paramref name="onFrame"/> as a managed array. In a browser
    /// prefer the <see cref="TypedArray"/> overload.
    /// </summary>
    public async Task<ImageInfo> DecodeFramesAsync(
        ReadOnlyMemory<byte> file, Func<ImageFrameInfo, DecodedImage, Task> onFrame,
        Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var detected = DetectManaged(file);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.Gif: return await Gif.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.WebP: return await WebP.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.Avif: return await Avif.DecodeFramesAsync(file, onFrame, want, format, null, cancellationToken);
            case ImageFormat.Jpeg or ImageFormat.Bmp or ImageFormat.Psd: break;
            default: throw NotSupported(detected);
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (want is not null && !want(0)) return await ReadInfoAsync(file);
        var image = await DecodeAsync(file, format);
        await onFrame(StillFrame(image.Info), image);
        return image.Info;
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>Read the facts about an image file held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> ReadInfoAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadInfoAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>
    /// Decode an image file held in a JS typed array (browser accelerators only); the pixels come back as a JS
    /// <see cref="Uint8Array"/> and never enter the .NET heap. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8)
    {
        var head = await DetectTypedArrayAsync(file);
        switch (head)
        {
            case ImageFormat.Png: return await Png.DecodeAsync(file, format);
            case ImageFormat.Jpeg: return await Jpeg.DecodeAsync(file, format);
            case ImageFormat.Gif: return await Gif.DecodeAsync(file, format);
            case ImageFormat.Bmp: return await Bmp.DecodeAsync(file, format);
            case ImageFormat.WebP: return await WebP.DecodeAsync(file, format);
            case ImageFormat.Avif: return await Avif.DecodeAsync(file, format);
            case ImageFormat.Psd: return await Psd.DecodeAsync(file, format);
            default: throw NotSupported(head);
        }
    }

    /// <summary>The frames of an image file held in a JS typed array (browser accelerators only; one for a still image).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageFrameInfo[]> ReadFramesAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadFramesAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>How often an image file held in a JS typed array plays: 0 = without end, 1 = once (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<int> ReadPlayCountAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadPlayCountAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>
    /// Decode frame <paramref name="frameIndex"/> of an image file held in a JS typed array (browser accelerators only): the full canvas as displayed, as a JS
    /// <see cref="Uint8Array"/>. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeFrameAsync(TypedArray file, int frameIndex, PixelFormat format = PixelFormat.Rgba8)
    {
        var detected = await DetectTypedArrayAsync(file);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Gif: return await Gif.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.WebP: return await WebP.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Avif: return await Avif.DecodeFrameAsync(file, frameIndex, format);
            case ImageFormat.Jpeg: RequireFirstFrame(frameIndex); return await Jpeg.DecodeAsync(file, format);
            case ImageFormat.Bmp: RequireFirstFrame(frameIndex); return await Bmp.DecodeAsync(file, format);
            case ImageFormat.Psd: RequireFirstFrame(frameIndex); return await Psd.DecodeAsync(file, format);
            default: throw NotSupported(detected);
        }
    }

    /// <summary>
    /// Decode the frames of an image file held in a JS typed array in one pass (browser accelerators only): each wanted frame's full canvas comes to
    /// <paramref name="onFrame"/> as a JS <see cref="Uint8Array"/>, which the callback disposes.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> DecodeFramesAsync(
        TypedArray file, Func<ImageFrameInfo, DecodedImageJS, Task> onFrame,
        Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var detected = await DetectTypedArrayAsync(file);
        switch (detected)
        {
            case ImageFormat.Png: return await Png.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.Gif: return await Gif.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.WebP: return await WebP.DecodeFramesAsync(file, onFrame, want, format, cancellationToken);
            case ImageFormat.Avif: return await Avif.DecodeFramesAsync(file, onFrame, want, format, null, cancellationToken);
            case ImageFormat.Jpeg or ImageFormat.Bmp or ImageFormat.Psd: break;
            default: throw NotSupported(detected);
        }
        cancellationToken.ThrowIfCancellationRequested();
        if (want is not null && !want(0)) return await ReadInfoAsync(file);
        var image = await DecodeAsync(file, format);
        await onFrame(StillFrame(image.Info), image);
        return image.Info;
    }

    [SupportedOSPlatform("browser")]
    private async Task<ImageFormat> DetectTypedArrayAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await DetectOnDeviceAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>Release the format decoders and buffers.</summary>
    public void Dispose()
    {
        _png?.Dispose();
        _jpeg?.Dispose();
        _gif?.Dispose();
        _bmp?.Dispose();
        _webp?.Dispose();
        _avif?.Dispose();
        _psd?.Dispose();
        _stageIn.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// One entry point for "decode whatever image file this is": the format is sniffed from the first bytes and the
// call is forwarded to the format's decoder (created lazily, so a consumer that only ever sees PNGs never
// compiles the JPEG kernels). Same three-overload shape as every codec in this library.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.Codecs.Images.Gif;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.Png;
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

    private static Exception NotSupported(ImageFormat format) => format == ImageFormat.Unknown
        ? new ImageDecodeException(ImageFormat.Unknown, "unrecognised image format")
        : new NotSupportedException($"Decoding {format} is not available in this build yet.");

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
            default: throw NotSupported(detected);
        }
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
            default: throw NotSupported(detected);
        }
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
            default: throw NotSupported(head);
        }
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
        _stageIn.Dispose();
    }
}

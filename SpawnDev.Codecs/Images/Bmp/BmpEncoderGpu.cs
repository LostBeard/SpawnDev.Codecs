// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BMP encoder, accelerator-resident. The host makes the header and decides where everything goes; the rows, padded and bottom-up or top-down, the palette and
// the RLE codes are written by kernels (BmpEncodeKernels) straight from the RGBA8 source. The managed / TypedArray overloads move the finished file to the sink.
//
//   Format                      Header                                 Contents
//   Bgra32                      V4, BI_BITFIELDS                       alpha is kept; browsers and Pillow read it as RGBA
//   Bgrx32, Bgr24, Rgb555       BITMAPINFOHEADER, BI_RGB               alpha is dropped (not composited): the colours are written as they are
//   Rgb565                      BITMAPINFOHEADER and three masks       samples are rounded to the nearest level
//   Argb1555, Argb4444          V4, BI_BITFIELDS
//   Indexed8, Indexed4,         BITMAPINFOHEADER, BI_RGB, BI_RLE8      alpha is ignored. The palette is found on the accelerator (ExactPaletteBuilder, sorted ascending
//   Indexed1                    or BI_RLE4                             by 0xRRGGBB); an image with too many colours is refused, or reduced to MaxColors
//                                                                      (ColorQuantizerGpu)
// With an ICC profile the header is a V5 one, and the profile stands behind the pixels.

using System.Buffers.Binary;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Bmp;

/// <summary>Pixel layout written by <see cref="BmpEncoderGpu"/>.</summary>
public enum BmpEncodeFormat
{
    /// <summary>32 bit BGRA with alpha (V4 header, BI_BITFIELDS).</summary>
    Bgra32 = 0,
    /// <summary>24 bit BGR; alpha is dropped.</summary>
    Bgr24 = 1,
    /// <summary>8 bit palette; needs at most 256 distinct RGB colours, or <see cref="BmpEncodeOptions.MaxColors"/>.</summary>
    Indexed8 = 2,
    /// <summary>4 bit palette; needs at most 16 distinct RGB colours, or <see cref="BmpEncodeOptions.MaxColors"/>.</summary>
    Indexed4 = 3,
    /// <summary>1 bit palette; needs at most 2 distinct RGB colours, or <see cref="BmpEncodeOptions.MaxColors"/>.</summary>
    Indexed1 = 4,
    /// <summary>16 bit: 5 bits red, 6 green, 5 blue; alpha is dropped.</summary>
    Rgb565 = 5,
    /// <summary>16 bit: 5 bits each, one unused; alpha is dropped.</summary>
    Rgb555 = 6,
    /// <summary>16 bit: 1 bit alpha (128 and more is opaque) and 5 for each colour (V4 header).</summary>
    Argb1555 = 7,
    /// <summary>16 bit: 4 bits each, alpha too (V4 header).</summary>
    Argb4444 = 8,
    /// <summary>32 bit BGR with an unused byte that is 0; alpha is dropped.</summary>
    Bgrx32 = 9,
}

/// <summary>Options for <see cref="BmpEncoderGpu"/>.</summary>
public sealed record BmpEncodeOptions
{
    /// <summary>Pixel layout to write. Default <see cref="BmpEncodeFormat.Bgra32"/>.</summary>
    public BmpEncodeFormat Format { get; init; } = BmpEncodeFormat.Bgra32;
    /// <summary>
    /// Formats with a palette: 1 to 256, the most colours the file may have (and no more than its bits can number). An image with more is drawn with the palette of so many
    /// colours that comes closest to it; one with fewer keeps its own. Null (the default): the file has the image's exact colours or is refused.
    /// </summary>
    public int? MaxColors { get; init; }
    /// <summary>Dithering of an image that <see cref="MaxColors"/> reduces.</summary>
    public PaletteDither Dither { get; init; } = PaletteDither.None;
    /// <summary>
    /// <see cref="BmpEncodeFormat.Indexed8"/> and <see cref="BmpEncodeFormat.Indexed4"/>: run-length encoding (BI_RLE8, BI_RLE4), as short as it gets for each 255 pixels
    /// of a row. Few-coloured drawings shrink a lot, photos grow a little.
    /// </summary>
    public bool Compressed { get; init; }
    /// <summary>The first row of the file is the top one (a negative height in the header). Not with <see cref="Compressed"/>. Some programs do not read such files.</summary>
    public bool TopDown { get; init; }
    /// <summary>Pixels per inch, written as pixels per metre; 0: the file does not say.</summary>
    public double DotsPerInch { get; init; } = 72;
    /// <summary>ICC colour profile (null = none): it goes behind the pixels, and the file gets a V5 header. It describes the samples; they are not changed.</summary>
    public byte[]? IccProfile { get; init; }
}

/// <summary>BMP encoder running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance.</remarks>
public sealed class BmpEncoderGpu : IDisposable
{
    private const int FileHeader = 14, InfoHeader = 40, V4Header = 108, V5Header = 124;

    private readonly Accelerator _accelerator;
    private readonly BmpEncodeKernels _kernels;
    private readonly ExactPaletteBuilder _palette;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _params;
    private ColorQuantizerGpu? _quantizer;     // these two for the first image that is reduced
    private StageBuffer<byte>? _reduced;
    private readonly StageBuffer<byte> _header;
    private readonly StageBuffer<int> _choices, _ends, _lanes;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public BmpEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new BmpEncodeKernels(accelerator);
        _palette = new ExactPaletteBuilder(accelerator);
        _params = accelerator.Allocate1D<int>(BmpEncodeParam.Size);
        _header = new StageBuffer<byte>(accelerator);
        _choices = new StageBuffer<int>(accelerator);
        _ends = new StageBuffer<int>(accelerator);
        _lanes = new StageBuffer<int>(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
    }

    /// <summary>
    /// Compile and load the kernels that files with <paramref name="options"/> need (default: <see cref="BmpEncodeFormat.Bgra32"/>), so that the first encode does not wait
    /// for them. The loads start together (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public async Task WarmUpAsync(BmpEncodeOptions? options = null)
    {
        options ??= new BmpEncodeOptions();
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        if (IsIndexed(options.Format)) await _palette.EnsureKernelsAsync();
        if (options.MaxColors is not null) await Quantizer.EnsureKernelsAsync(remap: true);
        await _kernels.EnsureKernelsAsync(options.Compressed);
    }

    private ColorQuantizerGpu Quantizer => _quantizer ??= new ColorQuantizerGpu(_accelerator);

    /// <summary>The bits of blue, green, red and alpha, from the lowest bit on (none: a palette, or whole bytes of BGR).</summary>
    private static (int Blue, int Green, int Red, int Alpha) ChannelBits(BmpEncodeFormat f) => f switch
    {
        BmpEncodeFormat.Bgra32 => (8, 8, 8, 8),
        BmpEncodeFormat.Bgrx32 => (8, 8, 8, 0),
        BmpEncodeFormat.Rgb565 => (5, 6, 5, 0),
        BmpEncodeFormat.Rgb555 => (5, 5, 5, 0),
        BmpEncodeFormat.Argb1555 => (5, 5, 5, 1),
        BmpEncodeFormat.Argb4444 => (4, 4, 4, 4),
        _ => default,
    };

    private static int BitsPerPixel(BmpEncodeFormat f) => f switch
    {
        BmpEncodeFormat.Bgra32 or BmpEncodeFormat.Bgrx32 => 32,
        BmpEncodeFormat.Bgr24 => 24,
        BmpEncodeFormat.Rgb565 or BmpEncodeFormat.Rgb555 or BmpEncodeFormat.Argb1555 or BmpEncodeFormat.Argb4444 => 16,
        BmpEncodeFormat.Indexed8 => 8,
        BmpEncodeFormat.Indexed4 => 4,
        BmpEncodeFormat.Indexed1 => 1,
        _ => throw new ArgumentOutOfRangeException(nameof(f)),
    };

    private static bool IsIndexed(BmpEncodeFormat f) => BitsPerPixel(f) <= 8;

    /// <summary>The header says which bits belong to which channel.</summary>
    private static bool HasMasks(BmpEncodeFormat f) => f is BmpEncodeFormat.Bgra32 or BmpEncodeFormat.Rgb565 or BmpEncodeFormat.Argb1555 or BmpEncodeFormat.Argb4444;

    private static long RowStride(int width, BmpEncodeFormat f) => (((long)width * BitsPerPixel(f) + 31) / 32) * 4;

    private static int ProfileBytes(BmpEncodeOptions o) => o.IccProfile?.Length ?? 0;

    /// <summary>Bytes before the palette.</summary>
    private static int HeaderBytes(BmpEncodeOptions o) =>
        FileHeader + (ProfileBytes(o) > 0 ? V5Header : !HasMasks(o.Format) ? InfoHeader : ChannelBits(o.Format).Alpha > 0 ? V4Header : InfoHeader + 12);

    private static void ValidateSize(int width, int height)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if ((long)width * height * 4 > int.MaxValue - 2048)
            throw new ArgumentOutOfRangeException(nameof(width), $"{width}x{height} is too large for one BMP.");
    }

    private static void ValidateOptions(BmpEncodeOptions o)
    {
        if (!Enum.IsDefined(o.Format)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown format.");
        if (o.MaxColors is < 1 or > ColorQuantizerGpu.MaxColours) throw new ArgumentOutOfRangeException(nameof(o), "MaxColors must be 1..256.");
        if (o.MaxColors is not null && !IsIndexed(o.Format)) throw new ArgumentException("MaxColors needs a format with a palette.", nameof(o));
        if (!Enum.IsDefined(o.Dither)) throw new ArgumentOutOfRangeException(nameof(o), "Unknown dither mode.");
        if (!(o.DotsPerInch >= 0 && o.DotsPerInch <= 50_000_000)) throw new ArgumentOutOfRangeException(nameof(o), "DotsPerInch must be 0 (none) or a density.");
        if (!o.Compressed) return;
        if (o.Format is not (BmpEncodeFormat.Indexed8 or BmpEncodeFormat.Indexed4)) throw new ArgumentException("Only Indexed8 and Indexed4 can be compressed.", nameof(o));
        if (o.TopDown) throw new ArgumentException("A compressed BMP cannot be top-down: the format forbids it.", nameof(o));
    }

    private static long ChunksPerRow(int width) => (width + BmpEncodeKernels.ChunkPixels - 1L) / BmpEncodeKernels.ChunkPixels;

    /// <summary>The most bytes of the pixels: exact without compression; with it, a row of literals.</summary>
    private static long MaxDataBytes(int width, int height, BmpEncodeOptions o)
    {
        if (!o.Compressed) return RowStride(width, o.Format) * height;
        int perWord = 16 / BitsPerPixel(o.Format);
        long Chunk(int n) => Math.Min(2L * n, 2 + 2 * ((n + perWord - 1) / perWord));
        long row = (ChunksPerRow(width) - 1) * Chunk(BmpEncodeKernels.ChunkPixels) + Chunk((width - 1) % BmpEncodeKernels.ChunkPixels + 1) + 2;
        return row * height;
    }

    /// <summary>
    /// Upper bound on the encoded size: exact for formats without a palette; the size with a full palette for the others, and with codes that save nothing for compressed ones.
    /// </summary>
    public static int GetMaxEncodedSize(int width, int height, BmpEncodeOptions? options = null)
    {
        ValidateSize(width, height);
        var o = options ?? new BmpEncodeOptions();
        ValidateOptions(o);
        long palette = IsIndexed(o.Format) ? 4L << BitsPerPixel(o.Format) : 0;
        return checked((int)(HeaderBytes(o) + palette + MaxDataBytes(width, height, o) + ProfileBytes(o)));
    }

    /// <summary>The file header and the DIB header.</summary>
    private static byte[] BuildHeader(int width, int height, BmpEncodeOptions o, int colours, long dataBytes)
    {
        var header = new byte[HeaderBytes(o)];
        void Put(int at, long value) => BinaryPrimitives.WriteUInt32LittleEndian(header.AsSpan(at), (uint)value);
        int profile = ProfileBytes(o), dib = profile > 0 ? V5Header : ChannelBits(o.Format).Alpha > 0 ? V4Header : InfoHeader;
        long dataStart = header.Length + 4L * colours;
        header[0] = (byte)'B';
        header[1] = (byte)'M';
        Put(2, dataStart + dataBytes + profile);
        Put(10, dataStart);
        Put(14, dib);
        Put(18, width);
        Put(22, o.TopDown ? -height : height);
        header[26] = 1;                                        // planes
        header[28] = (byte)BitsPerPixel(o.Format);
        Put(30, o.Compressed ? (o.Format == BmpEncodeFormat.Indexed8 ? 1 : 2) : HasMasks(o.Format) ? 3 : 0);
        Put(34, dataBytes);
        long perMetre = (long)Math.Round(o.DotsPerInch / 0.0254);
        Put(38, perMetre);
        Put(42, perMetre);
        Put(46, colours);
        if (HasMasks(o.Format))
        {
            var (b, g, r, a) = ChannelBits(o.Format);
            long Mask(int bits, int shift) => ((1L << bits) - 1) << shift;
            Put(54, Mask(r, b + g));
            Put(58, Mask(g, b));
            Put(62, Mask(b, 0));
            if (dib > InfoHeader) Put(66, Mask(a, b + g + r));
        }
        if (dib > InfoHeader) Put(70, profile > 0 ? 0x4D424544 : 0x57696E20);     // 'MBED': the profile is in the file; 'Win ': the system's colours
        if (dib == V5Header)
        {
            Put(122, 4);                                       // intent: perceptual (LCS_GM_IMAGES)
            Put(126, dataStart + dataBytes - FileHeader);      // from the DIB header on
            Put(130, profile);
        }
        return header;
    }

    /// <summary>
    /// Encode RGBA8 pixels that are already on the accelerator into a caller-owned output view. Only metadata
    /// scalars cross to the host.
    /// </summary>
    /// <param name="rgba">Tightly packed RGBA8, rows top to bottom (<c>width * height * 4</c> bytes).</param>
    /// <param name="width">Image width.</param>
    /// <param name="height">Image height.</param>
    /// <param name="output">Receives the file; at least <see cref="GetMaxEncodedSize"/> bytes.</param>
    /// <param name="options">Pixel layout, compression, metadata; default 32 bit BGRA.</param>
    /// <returns>The file length in bytes.</returns>
    /// <exception cref="InvalidOperationException">A format with a palette, more colours than it holds, and no <see cref="BmpEncodeOptions.MaxColors"/>.</exception>
    public async Task<int> EncodeAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, BmpEncodeOptions? options = null)
    {
        ValidateSize(width, height);
        options ??= new BmpEncodeOptions();
        ValidateOptions(options);
        int pixels = width * height;
        if (rgba.Length < (long)pixels * 4)
            throw new ArgumentException($"rgba must hold {(long)pixels * 4} bytes for {width}x{height}.", nameof(rgba));
        int max = GetMaxEncodedSize(width, height, options);
        if (output.Length < max)
            throw new ArgumentException($"output must hold {max} bytes (GetMaxEncodedSize).", nameof(output));
        int colours = 0;
        if (IsIndexed(options.Format)) (rgba, colours) = await FindPaletteAsync(rgba, width, height, options);
        await _kernels.EnsureKernelsAsync(options.Compressed);

        int headerBytes = HeaderBytes(options), dataStart = headerBytes + 4 * colours, profileBytes = ProfileBytes(options);
        var (blue, green, red, alpha) = ChannelBits(options.Format);
        var p = new int[BmpEncodeParam.Size];
        p[BmpEncodeParam.Bits] = BitsPerPixel(options.Format);
        p[BmpEncodeParam.Width] = width;
        p[BmpEncodeParam.Height] = height;
        p[BmpEncodeParam.HeaderBytes] = headerBytes;
        p[BmpEncodeParam.DataStart] = dataStart;
        p[BmpEncodeParam.Stride] = (int)RowStride(width, options.Format);
        p[BmpEncodeParam.Colours] = colours;
        p[BmpEncodeParam.TopDown] = options.TopDown ? 1 : 0;
        p[BmpEncodeParam.BlueBits] = blue;
        p[BmpEncodeParam.GreenBits] = green;
        p[BmpEncodeParam.RedBits] = red;
        p[BmpEncodeParam.AlphaBits] = alpha;
        p[BmpEncodeParam.Compressed] = options.Compressed ? 1 : 0;
        p[BmpEncodeParam.ChoiceInts] = (Math.Min(width, BmpEncodeKernels.ChunkPixels) + 3) / 4;

        int dataBytes, chunks = 0;
        if (options.Compressed)
        {
            chunks = (int)ChunksPerRow(width) * height;
            int lanes = BmpEncodeKernels.Lanes(chunks);
            _choices.Ensure((long)chunks * p[BmpEncodeParam.ChoiceInts]);
            _ends.Ensure(chunks);
            _lanes.Ensure(lanes + 1);
            _params.View.CopyFromCPU(ref p[0], p.Length);
            await _kernels.CodeRleAsync(rgba, _palette.Palette, _params.View, _choices.View, _ends.View, _lanes.View, chunks);
            await _accelerator.SynchronizeAsync();
            dataBytes = (await _lanes.View.SubView(lanes, 1).CopyToHostAsync())[0];
        }
        else dataBytes = checked((int)MaxDataBytes(width, height, options));

        p[BmpEncodeParam.DataEnd] = dataStart + dataBytes;
        _params.View.CopyFromCPU(ref p[0], p.Length);
        byte[] header = [.. BuildHeader(width, height, options, colours, dataBytes), .. options.IccProfile ?? []];
        _header.Ensure(header.Length);
        DeviceTransfer.Upload(_header.View, header);
        int total = dataStart + dataBytes + profileBytes;
        _kernels.Encode(rgba, output, _palette.Palette, _params.View, _header.View, total);
        if (options.Compressed) await _kernels.WriteRleAsync(rgba, _palette.Palette, _params.View, _choices.View, _ends.View, _lanes.View, output, chunks);
        await _accelerator.SynchronizeAsync();
        return total;
    }

    /// <summary>The image's colours into the palette, or those of the image that <see cref="BmpEncodeOptions.MaxColors"/> makes of it; returns the image to write and their number.</summary>
    private async Task<(ArrayView1D<byte, Stride1D.Dense> Rgba, int Colours)> FindPaletteAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, BmpEncodeOptions options)
    {
        await _palette.EnsureKernelsAsync();
        int pixels = width * height, room = 1 << BitsPerPixel(options.Format);
        int most = Math.Min(options.MaxColors ?? room, room);
        var state = await FindColoursAsync(rgba, pixels, most);
        if (state[ExactPaletteState.Exact] == 0)
        {
            if (options.MaxColors is null)
                throw new InvalidOperationException(
                    $"{options.Format} BMP needs at most {room} distinct colours; this image has more. Set MaxColors to reduce it, or use another format.");
            await Quantizer.EnsureKernelsAsync(remap: true);
            await Quantizer.FindPaletteAsync([(rgba, 0)], pixels, 4, most, alphaThreshold: 0);
            var reduced = (_reduced ??= new StageBuffer<byte>(_accelerator)).Ensure((long)pixels * 4).SubView(0, (long)pixels * 4);
            await Quantizer.RemapAsync(rgba, 0, width, height, 4, reduced, 0, options.Dither, ignoreAlpha: true);
            rgba = reduced;
            state = await FindColoursAsync(rgba, pixels, room);
        }
        return (rgba, state[ExactPaletteState.PaletteCount]);
    }

    /// <summary>The image's colours, if there are at most <paramref name="most"/>, into the palette; returns its state.</summary>
    private async Task<int[]> FindColoursAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int pixels, int most)
    {
        _palette.Reset();
        _palette.SetLimit(most);
        _palette.Insert(rgba, pixels, 0);
        _palette.Finish();
        await _accelerator.SynchronizeAsync();
        return await _palette.State.CopyToHostAsync();
    }

    // ------------------------------------------------------------------
    // Managed overload
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode managed RGBA8 pixels. Returns the file as a managed array (a terminal CPU sink; in a browser
    /// prefer the <see cref="TypedArray"/> overload).
    /// </summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, BmpEncodeOptions? options = null)
    {
        ValidateSize(width, height);
        if (rgba.Length < (long)width * height * 4)
            throw new ArgumentException($"rgba must hold {(long)width * height * 4} bytes for {width}x{height}.", nameof(rgba));
        _stageIn.Ensure(rgba.Length);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span);
        _stageOut.Ensure(GetMaxEncodedSize(width, height, options));
        int length = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    // ------------------------------------------------------------------
    // TypedArray overload (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode RGBA8 pixels held in a JS typed array (browser accelerators only). The pixels go to the GPU
    /// with <c>CopyFromJS</c> and the file comes back as a JS <see cref="Uint8Array"/>; none of it enters the
    /// .NET heap. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, BmpEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        ValidateSize(width, height);
        long length = rgba.ByteLength;
        if (length < (long)width * height * 4)
            throw new ArgumentException($"rgba must hold {(long)width * height * 4} bytes for {width}x{height}.", nameof(rgba));
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        _stageOut.Ensure(GetMaxEncodedSize(width, height, options));
        int encoded = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, encoded);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _palette.Dispose();
        _params.Dispose();
        _header.Dispose();
        _choices.Dispose();
        _ends.Dispose();
        _lanes.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _quantizer?.Dispose();
        _reduced?.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BMP decoder, 100% accelerator-resident. The host is a pure coordinator: it uploads the file (necessary I/O),
// dispatches the BmpKernels chain, and reads back the metadata block (a few dozen ints). The file bytes and the
// RGBA pixels never touch the host unless the caller asks for managed output.
//
// API shape (same as the PNG decoder): three overloads per entry point, all funnelling into the ArrayView1D one.
//   - ArrayView1D : file already on the accelerator, RGBA pixels written into a caller-owned view.
//   - TypedArray  : browser. JS bytes in via CopyFromJS, JS Uint8Array pixels out; nothing enters the .NET heap.
//   - ReadOnlyMemory<byte> : managed. Desktop and small inputs; pixels come back as byte[].
//
// Supported: BITMAPCOREHEADER (OS/2 1.x), OS/2 2.x headers of 16 to 64 bytes, BITMAPINFOHEADER and the V2 / V3 / V4 / V5
// headers; 1, 2, 4, 8 bit palette images (palettes shorter than 2^bpp allowed: out-of-range indices are opaque black);
// 16 bit (RGB555, RGB565, any BI_BITFIELDS layout); 24 bit; 32 bit (BI_RGB and BI_BITFIELDS / BI_ALPHABITFIELDS, any
// contiguous masks); 64 bit (fixed-point linear light, as GDI+ writes it); RLE4, RLE8 and OS/2's RLE24 and Huffman coding;
// JPEG and PNG files inside a BMP (BI_JPEG, BI_PNG); bottom-up and top-down (negative height) files; rows padded to 4 bytes.
// Of an array of bitmaps ("BA", OS/2) the first is decoded.
//
// Conventions (documented choices):
//   * Channels narrower than 8 bits expand by bit replication ((v << 3) | (v >> 2) for 5 bits); 16 bit data
//     with no masks is RGB555.
//   * Alpha: a 32-bit BI_RGB image carries alpha in its 4th byte, and so does any image whose BITFIELDS masks
//     include an alpha mask. If every alpha value of such an image is 0 the image is treated as opaque (the file
//     comes from a writer that stores padding there; browsers do the same). Images with no alpha channel are opaque.
//   * RLE and Huffman pixels not covered by the stream (skipped by delta / end-of-line codes) are transparent black.
//   * A palette that would reach into the pixel data ends there.
//   * An embedded JPEG or PNG is the picture as that file has it: its size and its first row at the top, whatever the BMP's
//     header says of them (writers do not agree on the sign of the height).
//   * Colour profiles are not applied: ReadMetadataAsync returns them.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Bmp;

/// <summary>What a BMP file says beside its pixels.</summary>
/// <param name="IccProfile">The colour profile in a V5 header's file; null: none.</param>
/// <param name="LinkedProfile">The name of a profile's file, for a V5 header that only points to one; null: none. (Take care: the name is the writer's, not yours.)</param>
/// <param name="DotsPerInchX">Horizontal resolution; 0: not said.</param>
/// <param name="DotsPerInchY">Vertical resolution; 0: not said.</param>
public sealed record BmpMetadata(byte[]? IccProfile, string? LinkedProfile, double DotsPerInchX, double DotsPerInchY);

/// <summary>BMP decoder running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance (the metadata block and staging buffers are shared).</remarks>
public sealed class BmpDecoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly BmpKernels _kernels;
    private readonly ImagePixelKernels _pixel;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _meta;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;
    private readonly StageBuffer<byte> _canvas;
    private readonly StageBuffer<int> _alphaA, _alphaB;
    private readonly StageBuffer<byte> _inner;      // the JPEG or PNG file of a BI_JPEG / BI_PNG image
    private Jpeg.JpegDecoderGpu? _jpeg;
    private Png.PngDecoderGpu? _png;
    private readonly bool _canRle;

    /// <summary>How large a picture may be. Files above it are refused with a <see cref="DecodeLimitException"/> before memory is taken for them; the facts about them stay readable.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>A decoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public BmpDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new BmpKernels(accelerator);
        _pixel = new ImagePixelKernels(accelerator);
        _meta = accelerator.Allocate1D<int>(BmpMeta.Size);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _canvas = new StageBuffer<byte>(accelerator);
        _alphaA = new StageBuffer<int>(accelerator);
        _alphaB = new StageBuffer<int>(accelerator);
        _inner = new StageBuffer<byte>(accelerator);
        // RLE and Huffman are sequential streams decoded by one thread that writes every pixel it draws: scatter stores,
        // which WebGL (Transform Feedback: a thread stores only its own slot) does not have.
        _canRle = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true });
    }

    // ------------------------------------------------------------------
    // Layout derived from the header facts (pure metadata arithmetic, 64-bit)
    // ------------------------------------------------------------------

    private sealed class Layout
    {
        public int Width, Height, Bpp, Compression, HeaderSize;
        public bool TopDown, HasAlphaChannel;
        public int RleBits;       // RLE: bits of a pixel in the stream (4, 8, 24); 0: not RLE
        public bool IsHuffman;
        public bool IsStream => RleBits > 0 || IsHuffman;
        public int Offset;        // of the pixel data
        public int StreamBytes;   // a stream or an embedded file: from the pixel data's offset to its end
        public ImageFormat Embedded = ImageFormat.Unknown;   // Jpeg or Png: the pixel data is such a file
        public int ChannelBits = 8;   // of the widest channel
        public readonly int[] HostSlots = new int[BmpMeta.Size - BmpMeta.HostWrittenStart];

        public ImageInfo ToInfo() => new(
            ImageFormat.Bmp, Width, Height, HasAlphaChannel || IsStream, Bpp <= 8 ? Bpp : Math.Clamp(ChannelBits, 8, 16));
    }

    private static string DescribeScanError(int[] m) => (BmpError)m[BmpMeta.Error] switch
    {
        BmpError.BadSignature => "not a BMP file (bad signature)",
        BmpError.TruncatedHeader => "file is truncated (ends inside the headers)",
        BmpError.UnsupportedHeader => $"unsupported DIB header size {m[BmpMeta.HeaderSize]}",
        var e => e.ToString(),
    };

    private static void SetSlot(Layout l, int slot, int value) => l.HostSlots[slot - BmpMeta.HostWrittenStart] = value;

    /// <summary>Width and shift of a contiguous channel mask; throws when it is not contiguous.</summary>
    private static (int shift, int bits) ParseMask(uint mask, string name, int bpp)
    {
        if (mask == 0) return (0, 0);
        int shift = System.Numerics.BitOperations.TrailingZeroCount(mask);
        uint run = mask >> shift;
        if ((run & (run + 1)) != 0)
            throw new ImageDecodeException(ImageFormat.Bmp, $"{name} channel mask 0x{mask:X8} is not contiguous");
        if (bpp == 16 && mask > 0xFFFF)
            throw new ImageDecodeException(ImageFormat.Bmp, $"{name} channel mask 0x{mask:X8} does not fit a 16 bit pixel");
        return (shift, System.Numerics.BitOperations.PopCount(mask));
    }

    private static Layout ComputeLayout(int[] m)
    {
        if ((BmpError)m[BmpMeta.Error] != BmpError.None)
            throw new ImageDecodeException(ImageFormat.Bmp, DescribeScanError(m));

        var l = new Layout();
        l.HeaderSize = m[BmpMeta.HeaderSize];
        int rawHeight = m[BmpMeta.Height];
        long fileLength = m[BmpMeta.FileLength];
        long offBits = (uint)m[BmpMeta.OffBits];
        l.Width = m[BmpMeta.Width];
        l.TopDown = rawHeight < 0;
        long absHeight = Math.Abs((long)rawHeight);
        l.Bpp = m[BmpMeta.Bpp];
        l.Compression = m[BmpMeta.Compression];
        l.Offset = (int)Math.Min(offBits, int.MaxValue);

        if (l.Width <= 0 || absHeight <= 0 || absHeight > int.MaxValue)
            throw new ImageDecodeException(ImageFormat.Bmp, $"invalid image size {l.Width}x{rawHeight}");
        if ((long)l.Width * absHeight * 4 > int.MaxValue)
            throw new ImageDecodeException(ImageFormat.Bmp, $"image {l.Width}x{absHeight} is too large");
        l.Height = (int)absHeight;
        if (m[BmpMeta.Planes] != 1)
            throw new ImageDecodeException(ImageFormat.Bmp, $"invalid plane count {m[BmpMeta.Planes]} (must be 1)");

        int bpp = l.Bpp;
        int comp = l.Compression;
        // Sizes that only OS/2 2.x has (its 40 bytes are the same as Windows', but for what 3 and 4 mean).
        bool os2 = l.HeaderSize is >= 16 and < 40 or > 40 and <= 64 and not (52 or 56);
        int head = m[BmpMeta.DataHead];
        bool jpeg = (head & 0xFFFFFF) == 0xFFD8FF, png = head == 0x474E5089;
        switch (comp)
        {
            case 0:
                if (bpp is not (1 or 2 or 4 or 8 or 16 or 24 or 32 or 64))
                    throw new ImageDecodeException(ImageFormat.Bmp, $"unsupported bit depth {bpp}");
                break;
            case 1:
                if (bpp != 8) throw new ImageDecodeException(ImageFormat.Bmp, $"RLE8 compression with {bpp} bits per pixel");
                l.RleBits = 8;
                break;
            case 2:
                if (bpp != 4) throw new ImageDecodeException(ImageFormat.Bmp, $"RLE4 compression with {bpp} bits per pixel");
                l.RleBits = 4;
                break;
            case 3 when bpp == 1 || os2:
                if (bpp != 1) throw new ImageDecodeException(ImageFormat.Bmp, $"Huffman compression with {bpp} bits per pixel");
                l.IsHuffman = true;
                break;
            case 3:
            case 6:
                if (bpp is not (16 or 32))
                    throw new ImageDecodeException(ImageFormat.Bmp, $"BITFIELDS compression with {bpp} bits per pixel (only 16 and 32 are valid)");
                break;
            case 4 when os2 || (l.HeaderSize == 40 && bpp == 24 && !jpeg):
                if (bpp != 24) throw new ImageDecodeException(ImageFormat.Bmp, $"RLE24 compression with {bpp} bits per pixel");
                l.RleBits = 24;
                break;
            case 4:
                if (!jpeg) throw new ImageDecodeException(ImageFormat.Bmp, "BI_JPEG compression without a JPEG file");
                l.Embedded = ImageFormat.Jpeg;
                break;
            case 5:
                if (!png) throw new ImageDecodeException(ImageFormat.Bmp, "BI_PNG compression without a PNG file");
                l.Embedded = ImageFormat.Png;
                break;
            default:
                throw new ImageDecodeException(ImageFormat.Bmp, $"unsupported compression {comp}");
        }
        if (l.IsStream && l.TopDown)
            throw new ImageDecodeException(ImageFormat.Bmp, $"{(l.IsHuffman ? "Huffman" : "RLE")} bitmaps cannot be top-down");

        if (offBits < m[BmpMeta.PaletteOffset])
            throw new ImageDecodeException(ImageFormat.Bmp, $"pixel data offset {offBits} lies inside the headers");

        // Palette.
        int entrySize = l.HeaderSize == 12 ? 3 : 4;
        int palCount = 0;
        if (l.Embedded != ImageFormat.Unknown)
        {
            if (offBits >= fileLength) throw new ImageDecodeException(ImageFormat.Bmp, $"file is truncated (pixel data offset {offBits}, file is {fileLength} bytes)");
            long size = (uint)m[BmpMeta.ImageSize], left = fileLength - offBits;
            l.StreamBytes = (int)(size == 0 || size > left ? left : size);
            return l;
        }
        if (bpp <= 8)
        {
            long max = 1L << bpp;
            long clr = (uint)m[BmpMeta.ClrUsed];
            palCount = (int)(clr == 0 || clr > max ? max : clr);
            // It ends where the pixels begin: some writers leave the full number in a file with fewer colours, or a senseless one.
            palCount = (int)Math.Clamp((offBits - m[BmpMeta.PaletteOffset]) / entrySize, 0, palCount);
            if ((long)m[BmpMeta.PaletteOffset] + (long)palCount * entrySize > fileLength)
                throw new ImageDecodeException(ImageFormat.Bmp, "file is truncated (ends inside the palette)");
        }
        if (offBits >= fileLength)
            throw new ImageDecodeException(ImageFormat.Bmp, $"file is truncated (pixel data offset {offBits}, file is {fileLength} bytes)");

        // Channel layout of 16 / 32 bit pixels.
        uint maskR = 0, maskG = 0, maskB = 0, maskA = 0;
        if (bpp == 16 && comp == 0)
        {
            maskR = 0x7C00; maskG = 0x03E0; maskB = 0x001F;
        }
        else if (bpp == 32 && comp == 0)
        {
            maskR = 0x00FF0000; maskG = 0x0000FF00; maskB = 0x000000FF; maskA = 0xFF000000;
        }
        else if (bpp is 16 or 32 && comp != 0)
        {
            maskR = (uint)m[BmpMeta.MaskR]; maskG = (uint)m[BmpMeta.MaskG];
            maskB = (uint)m[BmpMeta.MaskB]; maskA = (uint)m[BmpMeta.MaskA];
            if ((maskR | maskG | maskB) == 0)
                throw new ImageDecodeException(ImageFormat.Bmp, "BITFIELDS image without a red, green or blue mask");
        }
        var (shR, bitsR) = ParseMask(maskR, "red", bpp);
        var (shG, bitsG) = ParseMask(maskG, "green", bpp);
        var (shB, bitsB) = ParseMask(maskB, "blue", bpp);
        var (shA, bitsA) = ParseMask(maskA, "alpha", bpp);
        l.HasAlphaChannel = bitsA > 0 || bpp == 64;
        l.ChannelBits = bpp == 64 ? 16 : Math.Max(Math.Max(bitsR, bitsG), Math.Max(bitsB, bitsA));

        // Pixel data must lie inside the file.
        if (!l.IsStream)
        {
            long stride = (((long)l.Width * bpp + 31) / 32) * 4;
            long needed = stride * l.Height;
            if (offBits + needed > fileLength)
                throw new ImageDecodeException(ImageFormat.Bmp,
                    $"file is truncated (pixel data needs {needed} bytes at offset {offBits}, file is {fileLength} bytes)");
            SetSlot(l, BmpMeta.Stride, (int)stride);
        }
        else
        {
            l.StreamBytes = (int)(fileLength - offBits);
            SetSlot(l, BmpMeta.RlePos, (int)offBits);   // the kernels' state: the stream's first byte, column 0 of the bottom row
            SetSlot(l, BmpMeta.RleBits, l.RleBits);
            SetSlot(l, BmpMeta.RleWraps, os2 ? 1 : 0);
        }
        SetSlot(l, BmpMeta.TopDown, l.TopDown ? 1 : 0);
        SetSlot(l, BmpMeta.PaletteCount, palCount);
        SetSlot(l, BmpMeta.EntrySize, entrySize);
        SetSlot(l, BmpMeta.ShiftR, shR); SetSlot(l, BmpMeta.BitsR, bitsR);
        SetSlot(l, BmpMeta.ShiftG, shG); SetSlot(l, BmpMeta.BitsG, bitsG);
        SetSlot(l, BmpMeta.ShiftB, shB); SetSlot(l, BmpMeta.BitsB, bitsB);
        SetSlot(l, BmpMeta.ShiftA, shA); SetSlot(l, BmpMeta.BitsA, bitsA);
        SetSlot(l, BmpMeta.HasAlphaChannel, l.HasAlphaChannel ? 1 : 0);
        SetSlot(l, BmpMeta.AlphaSeen, 0);
        SetSlot(l, BmpMeta.AbsHeight, l.Height);
        // The effective masks (the file's, or the BI_RGB defaults) are what the pixel kernels read.
        SetSlot(l, BmpMeta.EffMaskR, (int)maskR);
        SetSlot(l, BmpMeta.EffMaskG, (int)maskG);
        SetSlot(l, BmpMeta.EffMaskB, (int)maskB);
        SetSlot(l, BmpMeta.EffMaskA, (int)maskA);
        return l;
    }

    // ------------------------------------------------------------------
    // Pipeline
    // ------------------------------------------------------------------

    // Kernels load lazily (awaited by ScanAsync, where every entry point starts): the constructor compiles nothing.
    private Task? _kernelsLoad;

    /// <summary>Load every kernel once, as one batch: one compiler-cache release for the whole codec (see KernelLoadBatch).</summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        await _kernels.EnsureKernelsAsync();
        await _pixel.EnsureKernelsAsync();
    }

    /// <summary>
    /// Compile and load every kernel the decoder uses, so the first decode does not wait for them. The loads start together
    /// (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public Task WarmUpAsync() => EnsureKernelsAsync();

    private async Task<int[]> ScanAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        if (fileLength <= 0 || fileLength > file.Length) throw new ArgumentOutOfRangeException(nameof(fileLength));
        await EnsureKernelsAsync();
        _kernels.Scan(file, fileLength, _meta.View);
        await _accelerator.SynchronizeAsync();
        return await _meta.View.CopyToHostAsync();
    }

    /// <summary>
    /// Read the facts about a BMP that is on the accelerator (header scan + a metadata-sized readback; no
    /// pixels are decoded). Use the result to size the output buffer for
    /// <see cref="DecodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, PixelFormat)"/>.
    /// </summary>
    public async Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) =>
        (await OpenAsync(file, fileLength)).Info;

    /// <summary>The layout and the facts of a file; an embedded JPEG or PNG file is in <see cref="_inner"/> then, and the facts are those of that picture.</summary>
    private async Task<(Layout Layout, ImageInfo Info)> OpenAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var layout = ComputeLayout(await ScanAsync(file, fileLength));
        if (layout.Embedded == ImageFormat.Unknown) return (layout, layout.ToInfo());
        var inner = _inner.Ensure((layout.StreamBytes + 3) & ~3);
        await _kernels.ExtractAsync(file, inner, layout.Offset, layout.StreamBytes);
        var info = layout.Embedded == ImageFormat.Jpeg
            ? await (_jpeg ??= new Jpeg.JpegDecoderGpu(_accelerator)).ReadInfoAsync(inner, layout.StreamBytes)
            : await (_png ??= new Png.PngDecoderGpu(_accelerator)).ReadInfoAsync(inner, layout.StreamBytes);
        return (layout, info with { Format = ImageFormat.Bmp, FrameCount = 1 });
    }

    /// <summary>
    /// The colour profile and the resolution of a BMP on the accelerator. (Those of an embedded JPEG or PNG file are its own: this is what the BMP's header says.)
    /// </summary>
    public async Task<BmpMetadata> ReadMetadataAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        var m = await ScanAsync(file, fileLength);
        if ((BmpError)m[BmpMeta.Error] != BmpError.None) throw new ImageDecodeException(ImageFormat.Bmp, DescribeScanError(m));
        const int embedded = 0x4D424544, linked = 0x4C494E4B;   // 'MBED', 'LINK'
        byte[]? icc = null;
        string? name = null;
        int kind = m[BmpMeta.ColorSpaceType], offset = m[BmpMeta.ProfileOffset], size = m[BmpMeta.ProfileSize];
        if (kind is embedded or linked && offset > 0 && size > 0 && size <= fileLength - offset)
        {
            var copy = _inner.Ensure((size + 3) & ~3);
            await _kernels.ExtractAsync(file, copy, offset, size);
            byte[] data = await DeviceTransfer.DownloadAsync(copy, size);   // a small blob: metadata
            if (kind == embedded) icc = data;
            else name = System.Text.Encoding.Latin1.GetString(data).TrimEnd('\0');
        }
        return new BmpMetadata(icc, name, Math.Max(0, m[BmpMeta.PixelsPerMetreX]) * 0.0254, Math.Max(0, m[BmpMeta.PixelsPerMetreY]) * 0.0254);
    }

    /// <summary>
    /// Decode a BMP that is already on the accelerator into a caller-owned pixel view. Only metadata scalars
    /// cross to the host.
    /// </summary>
    /// <param name="file">The BMP file bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="output">Receives the tightly packed pixels; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="format">Pixel layout to produce (Rgba16 widens each 8-bit sample v to v * 257; channels of more than 8 bits keep up to 16).</param>
    /// <returns>The facts about the image.</returns>
    /// <exception cref="ImageDecodeException">The file is corrupt, truncated or uses an unsupported feature.</exception>
    public async Task<ImageInfo> DecodeAsync(
        ArrayView1D<byte, Stride1D.Dense> file, int fileLength,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var (layout, info) = await OpenAsync(file, fileLength);
        Limits.CheckPixels("BMP picture", info.Width, info.Height);
        long outBytes = info.GetPixelBufferSize(format);
        if (output.Length < outBytes)
            throw new ArgumentException($"output must hold {outBytes} bytes for {info.Width}x{info.Height} {format}.", nameof(output));
        await RunPipelineAsync(file, layout, info, output, format);
        return info;
    }

    private async Task<ImageInfo> DecodeToStageAsync(int fileLength, PixelFormat format)
    {
        var (layout, info) = await OpenAsync(_stageIn.View, fileLength);
        Limits.CheckPixels("BMP picture", info.Width, info.Height);
        _stageOut.Ensure(info.GetPixelBufferSize(format));
        await RunPipelineAsync(_stageIn.View, layout, info, _stageOut.View, format);
        return info;
    }

    private async Task RunPipelineAsync(
        ArrayView1D<byte, Stride1D.Dense> file, Layout layout, ImageInfo info,
        ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format)
    {
        if (layout.Embedded == ImageFormat.Jpeg)
        {
            _jpeg!.Limits = Limits;
            await _jpeg.DecodeAsync(_inner.View, layout.StreamBytes, output, format);
            return;
        }
        if (layout.Embedded == ImageFormat.Png)
        {
            _png!.Limits = Limits;
            await _png.DecodeAsync(_inner.View, layout.StreamBytes, output, format);
            return;
        }
        int pixels = info.Width * info.Height;
        bool deep = layout.Bpp == 64 || (format == PixelFormat.Rgba16 && layout.ChannelBits > 8);
        var canvas = format == PixelFormat.Rgba8 || deep ? output : _canvas.Ensure((long)pixels * 4);

        _meta.View.SubView(BmpMeta.HostWrittenStart, layout.HostSlots.Length)
             .CopyFromCPU(ref layout.HostSlots[0], layout.HostSlots.Length);

        if (layout.IsStream)
        {
            if (!_canRle)
                throw new NotSupportedException(
                    $"{(layout.IsHuffman ? "Huffman" : "RLE")}-compressed BMP decoding needs scatter stores, which the {_accelerator.AcceleratorType} accelerator does not have.");
            // Pixels the stream never covers stay transparent black.
            canvas.SubView(0, (long)pixels * 4).MemSetToZero();
            if (layout.IsHuffman) await _kernels.HuffmanAsync(file, canvas, _meta.View, layout.StreamBytes, pixels);
            else await _kernels.RleAsync(file, canvas, _meta.View, layout.StreamBytes, pixels);
        }
        else
        {
            int alphaInts = BmpKernels.AlphaBufferInts(pixels);
            var alphaA = _alphaA.Ensure(alphaInts);
            var alphaB = _alphaB.Ensure(alphaInts);
            ArrayView<int> alphaSeen = alphaA.SubView(0, 1);
            if (layout.HasAlphaChannel) alphaSeen = _kernels.AlphaScan(file, _meta.View, alphaA, alphaB, pixels);
            if (deep) await _kernels.DeepAsync(file, output, _meta.View, alphaSeen, pixels, format == PixelFormat.Rgba16);
            else _kernels.Convert(file, canvas, _meta.View, alphaSeen, pixels);
        }
        if (format == PixelFormat.Rgba16 && !deep) _pixel.Widen(canvas, output, pixels * 4);
        await _accelerator.SynchronizeAsync();

        int status = (await _meta.View.SubView(BmpMeta.Error, 1).CopyToHostAsync())[0];
        if (status == (int)BmpError.RleTruncated)
            throw new ImageDecodeException(ImageFormat.Bmp, "RLE data is truncated (ends inside an instruction)");
        if (status == (int)BmpError.RleOutOfBounds)
            throw new ImageDecodeException(ImageFormat.Bmp, "RLE data draws outside the image");
        if (status == (int)BmpError.HuffmanTruncated)
            throw new ImageDecodeException(ImageFormat.Bmp, "Huffman data is truncated (ends inside the image)");
        if (status == (int)BmpError.HuffmanDamaged)
            throw new ImageDecodeException(ImageFormat.Bmp, "Huffman data is damaged (a code that does not exist, or a row that is too long)");
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>Read the facts about a managed BMP file (no pixels are decoded).</summary>
    public async Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadInfoAsync(_stageIn.View, file.Length);
    }

    /// <summary>The colour profile and the resolution of a managed BMP file.</summary>
    public async Task<BmpMetadata> ReadMetadataAsync(ReadOnlyMemory<byte> file)
    {
        StageManaged(file);
        return await ReadMetadataAsync(_stageIn.View, file.Length);
    }

    /// <summary>
    /// Decode a managed BMP file. Returns the pixels as a managed array (a terminal CPU sink; in a browser
    /// prefer the <see cref="TypedArray"/> overload).
    /// </summary>
    public async Task<DecodedImage> DecodeAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8)
    {
        StageManaged(file);
        var info = await DecodeToStageAsync(file.Length, format);
        var pixels = await DeviceTransfer.DownloadAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImage(info, pixels, format);
    }

    /// <summary>Not async: it holds a span.</summary>
    private void StageManaged(ReadOnlyMemory<byte> file)
    {
        if (file.IsEmpty) throw new ArgumentException("File is empty.", nameof(file));
        _stageIn.Ensure(file.Length);
        DeviceTransfer.Upload(_stageIn.View, file.Span);
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>Read the facts about a BMP held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> ReadInfoAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadInfoAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>The colour profile and the resolution of a BMP held in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<BmpMetadata> ReadMetadataAsync(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        return await ReadMetadataAsync(_stageIn.View, checked((int)length));
    }

    /// <summary>
    /// Decode a BMP held in a JS typed array (browser accelerators only). The bytes go to the GPU with
    /// <c>CopyFromJS</c> and the pixels come back as a JS <see cref="Uint8Array"/>; none of it enters the
    /// .NET heap. The caller disposes the result.
    /// </summary>
    /// <exception cref="NotSupportedException">The accelerator is not a browser accelerator.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8)
    {
        ArgumentNullException.ThrowIfNull(file);
        long length = file.ByteLength;
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, file);
        var info = await DecodeToStageAsync(checked((int)length), format);
        var pixels = await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, info.GetPixelBufferSize(format));
        return new DecodedImageJS(info, pixels, format);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        _pixel.Dispose();
        _meta.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _canvas.Dispose();
        _alphaA.Dispose();
        _alphaB.Dispose();
        _inner.Dispose();
        _jpeg?.Dispose();
        _png?.Dispose();
    }
}

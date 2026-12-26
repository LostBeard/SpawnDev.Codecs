// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// PNG encoder, 100% accelerator-resident for the pixel data: the host builds only the tiny header blob
// (signature + IHDR + text chunks) and dispatches PngEncodeKernels + the block-parallel DEFLATE kernels.
// Output is a valid PNG every decoder reads: one IDAT chunk per compressed block, a zlib header on the first
// and an Adler-32 trailer on the last.
//
// API shape (same as the other codecs): three overloads per entry point, all funnelling into the ArrayView1D one.
//   - ArrayView1D : RGBA pixels already on the accelerator, PNG bytes written into a caller-owned view, returns the length.
//   - TypedArray  : browser. JS pixels in via CopyFromJS, JS Uint8Array PNG out; nothing enters the .NET heap.
//   - ReadOnlyMemory<byte> : managed. Desktop and small inputs; the PNG comes back as byte[].
//
// Animations (APNG): PngEncoderGpu.Animation.cs.
//
// Input is RGBA8 (PixelFormat.Rgba8) or RGBA16 (little-endian, PixelFormat.Rgba16 -> 16-bit PNG). The file has the input's
// samples unless the options ask for another depth, a palette or the smallest type that holds the picture
// (PngSampleKernels); interlaced files (Adam7) are packed and filtered pass by pass.

using System.Text;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Png;

/// <summary>How the encoder chooses the PNG colour type.</summary>
public enum PngColorMode
{
    /// <summary>Smallest lossless type: gray, gray+alpha, RGB or RGBA depending on the pixels (one analysis pass on the accelerator).</summary>
    Auto = 0,
    /// <summary>Always RGBA.</summary>
    Rgba = 1,
    /// <summary>RGB; alpha is dropped.</summary>
    Rgb = 2,
    /// <summary>Gray from the red channel; alpha is dropped. Use only for gray input.</summary>
    Gray = 3,
    /// <summary>Gray from the red channel plus alpha. Use only for gray input.</summary>
    GrayAlpha = 4,
    /// <summary>
    /// A palette of the picture's colours, alpha included, with as few bits a pixel as they need. A picture of more than 256 colours is refused, or reduced to a palette if
    /// <see cref="PngEncodeOptions.MaxColors"/> says so.
    /// </summary>
    Palette = 5,
    /// <summary>
    /// The smallest type that holds the picture exactly, of all that PNG has: <see cref="Auto"/>'s, a palette, gray of 1, 2 or 4 bits, one transparent colour, 8 bits for
    /// 16-bit input that needs no more. Takes up to three passes over the pixels where <see cref="Auto"/> takes one.
    /// </summary>
    Smallest = 6,
}

/// <summary>Scanline filter selection.</summary>
public enum PngFilterMode
{
    /// <summary>
    /// Per row, the filter with the smallest sum of absolute differences (libpng's heuristic); none for palettes and samples of less than 8 bits, as in libpng.
    /// </summary>
    Adaptive = 0,
    /// <summary>Filter type 0 on every row.</summary>
    None = 1,
    /// <summary>Filter type 1 (Sub) on every row.</summary>
    Sub = 2,
    /// <summary>Filter type 2 (Up) on every row.</summary>
    Up = 3,
    /// <summary>Filter type 3 (Average) on every row.</summary>
    Average = 4,
    /// <summary>Filter type 4 (Paeth) on every row.</summary>
    Paeth = 5,
}

/// <summary>Options of <see cref="PngEncoderGpu"/>.</summary>
public sealed record PngEncodeOptions
{
    /// <summary>0 = stored, 1 = fast, 2 = default, 3 = best (lazy matching), 4 = Huffman codes only (zlib's Z_HUFFMAN_ONLY).</summary>
    public int CompressionLevel { get; init; } = 2;
    /// <summary>
    /// Compress as zlib does, with these settings: a picture's data become one stream, with the very bytes zlib writes for the same scanlines (what programs with libpng or
    /// Pillow get from their compression level). The files are smaller than with <see cref="CompressionLevel"/> and take longer. The container must be zlib's, without a
    /// dictionary. Null (the default): <see cref="CompressionLevel"/> and <see cref="BlockSize"/>.
    /// </summary>
    public DeflateEncodeOptions? Zlib { get; init; }
    /// <summary>Colour type selection.</summary>
    public PngColorMode ColorMode { get; init; } = PngColorMode.Auto;
    /// <summary>
    /// Bits a sample, 0 = the input's (the fewest possible for <see cref="PngColorMode.Palette"/> and <see cref="PngColorMode.Smallest"/>). 8 and 16 for every colour type but
    /// a palette; 1, 2 and 4 for <see cref="PngColorMode.Gray"/>; 1 to 8 for <see cref="PngColorMode.Palette"/>. Samples are rounded to the nearest level.
    /// </summary>
    public int BitDepth { get; init; }
    /// <summary>
    /// With <see cref="PngColorMode.Palette"/>: 1 to 256, the most colours the file may have (and no more than its <see cref="BitDepth"/> can number). A picture with more
    /// is drawn with the palette of so many colours, alpha included, that comes closest to it; one with fewer keeps its own. The frames of an animation share one palette.
    /// Null (the default): the file has the picture's exact colours or is refused.
    /// </summary>
    public int? MaxColors { get; init; }
    /// <summary>Dithering of a picture that <see cref="MaxColors"/> reduces.</summary>
    public PaletteDither Dither { get; init; } = PaletteDither.None;
    /// <summary>Interlaced file (Adam7): a viewer can show a coarse picture first. Such files are larger.</summary>
    public bool Interlaced { get; init; }
    /// <summary>Scanline filtering.</summary>
    public PngFilterMode Filter { get; init; } = PngFilterMode.Adaptive;
    /// <summary>Input pixel layout.</summary>
    public PixelFormat InputFormat { get; init; } = PixelFormat.Rgba8;
    /// <summary>
    /// Text chunks (keyword to text), e.g. ComfyUI's "prompt" and "workflow". Latin-1 text becomes tEXt, anything else iTXt (UTF-8).
    /// They are small host-built metadata chunks (including their CRC-32); the pixel data never touches the host.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TextChunks { get; init; }
    /// <summary>ICC colour profile, written as an iCCP chunk (null = none). It describes the samples; they are not changed.</summary>
    public byte[]? IccProfile { get; init; }
    /// <summary>EXIF data (TIFF structure, with or without the "Exif\0\0" prefix), written as an eXIf chunk (null = none).</summary>
    public byte[]? Exif { get; init; }
    /// <summary>XMP packet (UTF-8), written as an iTXt chunk with the keyword XML:com.adobe.xmp (null = none).</summary>
    public byte[]? Xmp { get; init; }
    /// <summary>Pixels per inch, written as a pHYs chunk (0 = none).</summary>
    public double DotsPerInch { get; init; }
    /// <summary>
    /// Any other chunks before the picture's data, as type and data (gAMA, cHRM, sRGB, cICP, sBIT, bKGD, tIME, sPLT, private ones ...), written in this order where the
    /// format wants them. Critical chunks and those the encoder writes itself are refused.
    /// </summary>
    public IReadOnlyList<(string Type, byte[] Data)>? ExtraChunks { get; init; }
    /// <summary>Input bytes per independently compressed block (1 KiB .. 1 MiB). Each block becomes one IDAT chunk.</summary>
    public int BlockSize { get; init; } = ZlibCompressorGpu.DefaultBlockSize;

    // ---- animations only (EncodeAnimationAsync) ----

    /// <summary>Animations: how often the frames play, 0 = forever.</summary>
    public int LoopCount { get; init; }
    /// <summary>Animations: how long each frame is shown, in milliseconds (0 .. 655350; above 65535 in steps of 10).</summary>
    public int FrameDelayMs { get; init; } = 100;
    /// <summary>Animations: a time for each frame instead of <see cref="FrameDelayMs"/>.</summary>
    public IReadOnlyList<int>? FrameDelaysMs { get; init; }
    /// <summary>
    /// Animations: what happens to each frame before the next one is drawn. Null together with <see cref="FrameBlends"/> (the default): the pictures given are the
    /// frames as they are shown, and the file has of each only the rectangle that differs from the one before. With either list the pictures are drawn by these
    /// rules, each written whole.
    /// </summary>
    public IReadOnlyList<FrameDispose>? FrameDisposals { get; init; }
    /// <summary>Animations: how each frame is drawn on the canvas (see <see cref="FrameDisposals"/>); null with disposals given: they replace it.</summary>
    public IReadOnlyList<FrameBlend>? FrameBlends { get; init; }
    /// <summary>Animations: the first picture is not a frame but what programs without animation show; the delays, disposals and blends are those of the others.</summary>
    public bool SeparateDefaultImage { get; init; }
}

/// <summary>PNG encoder running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance.</remarks>
public sealed partial class PngEncoderGpu : IDisposable
{
    private const int HeaderFixedBytes = 8 + 25;   // signature + IHDR chunk

    private readonly Accelerator _accelerator;
    private readonly PngEncodeKernels _kernels;
    private readonly LaunchPacer _pacer;
    private PngSampleKernels? _samples;
    private ColorQuantizerGpu? _quantizer;
    private StageBuffer<byte>? _reduced;
    private readonly int _wave;
    private readonly Dictionary<int, DeflateBlockRunner> _runners = new();
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _meta;
    private readonly MemoryBuffer1D<uint, Stride1D.Dense> _crcTable;
    private readonly StageBuffer<byte> _raw;
    private readonly StageBuffer<byte> _filtered;
    private readonly StageBuffer<byte> _header;
    private readonly StageBuffer<int> _layout;
    private readonly StageBuffer<int> _filterCosts;
    private readonly StageBuffer<uint> _crcPieces;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;

    /// <summary>Compare budget of a serial lazy (level 3) parse launch (tests lower it; the output does not depend on it).</summary>
    internal int ParseCompareBudget { get; set; } = DeflateGpu.ParseCompareBudget;

    /// <summary>Tests only: the serial-parse oracle (see DeflateBlockRunner.SerialParse).</summary>
    internal bool SerialParse { get; set; }

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    /// <param name="accelerator">The accelerator.</param>
    /// <param name="threadsPerWave">Blocks compressed concurrently; 0 = as many as fit in the runner's working-memory budget.</param>
    public PngEncoderGpu(Accelerator accelerator, int threadsPerWave = 0)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _wave = threadsPerWave;
        _kernels = new PngEncodeKernels(accelerator);
        _pacer = new LaunchPacer(accelerator);
        _meta = accelerator.Allocate1D<int>(PngEncMeta.Size * Adam7.Length);
        // CRC table + the zero-byte shift of one CRC piece (chunk CRCs are computed in parallel pieces).
        uint[] crcTable = Crc32Gpu.BuildTableWithShift();
        _crcTable = accelerator.Allocate1D<uint>(crcTable.Length);
        _crcTable.View.CopyFromCPU(crcTable);
        _raw = new StageBuffer<byte>(accelerator);
        _filtered = new StageBuffer<byte>(accelerator);
        _header = new StageBuffer<byte>(accelerator);
        _layout = new StageBuffer<int>(accelerator);
        _filterCosts = new StageBuffer<int>(accelerator);
        _crcPieces = new StageBuffer<uint>(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
    }

    /// <summary>Palettes, low bit depths and depth conversion: made for the first picture that needs them.</summary>
    private PngSampleKernels Samples => _samples ??= new PngSampleKernels(_accelerator);

    /// <summary>The block compressor of <paramref name="blockSize"/> (one per block size, made on first use).</summary>
    private DeflateBlockRunner GetRunner(int blockSize)
    {
        if (!_runners.TryGetValue(blockSize, out var runner))
        {
            runner = new DeflateBlockRunner(_accelerator, blockSize, _wave);
            _runners[blockSize] = runner;
        }
        return runner;
    }

    /// <summary>
    /// Compile and load every kernel the encoder uses (the DEFLATE kernels with them), so the first encode does not wait for
    /// them. The loads start together (a browser builds their pipelines side by side) and yield to the browser's event loop
    /// before each compile.
    /// </summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        await _kernels.EnsureKernelsAsync();
        await GetRunner(ZlibCompressorGpu.DefaultBlockSize).Kernels.EnsureKernelsAsync();
    }

    /// <summary>As <see cref="WarmUpAsync()"/>, for these options: with <see cref="PngEncodeOptions.Zlib"/> the kernels of zlib's compressor instead of the usual ones.</summary>
    public async Task WarmUpAsync(PngEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        CheckZlib(options);
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);
        await _kernels.EnsureKernelsAsync();
        if (options.ColorMode is PngColorMode.Palette or PngColorMode.Smallest || options.BitDepth is > 0 and < 8) await Samples.EnsureKernelsAsync();
        if (options.Zlib is { } zlib) await EnsureZlibKernelsAsync(zlib);
        else await GetRunner(options.BlockSize).Kernels.EnsureKernelsAsync();
    }

    // ------------------------------------------------------------------
    // Sizing
    // ------------------------------------------------------------------

    /// <summary>One pass of a picture (Adam7), or the whole picture: its pixels are those at (X + x * Dx, Y + y * Dy).</summary>
    private readonly record struct Pass(int X, int Y, int Dx, int Dy, int Width, int Height, int RowBytes, long Start);

    private static readonly (int X, int Y, int Dx, int Dy)[] Adam7 = { (0, 0, 8, 8), (4, 0, 8, 8), (0, 4, 4, 8), (2, 0, 4, 4), (0, 2, 2, 4), (1, 0, 2, 2), (0, 1, 1, 2) };

    /// <summary>The passes of a picture that have pixels, one behind the other in <paramref name="total"/> bytes of scanlines (a filter byte and the samples of each row).</summary>
    private static List<Pass> PassesOf(int width, int height, int bitsPerPixel, bool interlaced, out long total)
    {
        var passes = new List<Pass>();
        total = 0;
        foreach (var (x, y, dx, dy) in interlaced ? Adam7 : new[] { (0, 0, 1, 1) })
        {
            int w = (width - x + dx - 1) / dx, h = (height - y + dy - 1) / dy;
            if (w <= 0 || h <= 0) continue;
            long rowBytes = ((long)w * bitsPerPixel + 7) / 8;
            if (rowBytes >= int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "image too large");
            passes.Add(new Pass(x, y, dx, dy, w, h, (int)rowBytes, total));
            total += h * (rowBytes + 1);
        }
        return passes;
    }

    /// <summary>Bytes of a picture's scanlines in the widest type the options allow.</summary>
    private static long MaxFilteredLength(int width, int height, PngEncodeOptions options)
    {
        PassesOf(width, height, 4 * Math.Max(InputBytes(options) * 2, options.BitDepth), options.Interlaced, out long total);
        return total;
    }

    /// <summary>Upper bound of the encoded size; the output view of the ArrayView1D overload must be at least this long.</summary>
    public static long GetMaxEncodedSize(int width, int height, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException();
        CheckZlib(options);
        long filtered = MaxFilteredLength(width, height, options);
        long header = HeaderFixedBytes + PngChunkWriter.MetadataSize(options);
        if (options.ColorMode is PngColorMode.Palette or PngColorMode.Smallest) header += 12 + 3 * PngSampleKernels.MaxColours + 12 + PngSampleKernels.MaxColours;
        if (options.Zlib is { } zlib) return header + 12 + DeflateEncoderGpu.GetMaxCompressedSize(filtered, zlib) + 12 + 16;
        return header + (long)ChunksOf(filtered, options) * (12 + DeflateGpu.MaxBlockOutput(options.BlockSize)) + 6 + 12 + 16;
    }

    // ------------------------------------------------------------------
    // ArrayView1D overload: the implementation
    // ------------------------------------------------------------------

    /// <summary>
    /// Encode RGBA pixels that are on the accelerator into a PNG written to <paramref name="output"/> (at least
    /// <see cref="GetMaxEncodedSize(int, int, PngEncodeOptions?)"/> bytes). Only a few scalars cross to the host. Returns the PNG length.
    /// </summary>
    public async Task<int> EncodeAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        CheckPicture(width, height, options);
        int inBpp = InputBytes(options);
        long pixels = (long)width * height;
        if (rgba.Length < pixels * inBpp)
            throw new ArgumentException($"rgba must hold {pixels * inBpp} bytes.", nameof(rgba));
        long maxOut = GetMaxEncodedSize(width, height, options);
        if (output.Length < maxOut)
            throw new ArgumentException($"output must hold {maxOut} bytes.", nameof(output));
        // Kernels load lazily here, where every overload ends up (the DEFLATE runner loads its own): the constructor compiles nothing.
        await _kernels.EnsureKernelsAsync();

        (rgba, options, int[]? palette) = await ReduceAsync(rgba, width, height, 1, options);
        var type = await ChooseTypeAsync(rgba, width, height, 1, options, palette);
        if (!IsPlain(type, options)) await Samples.EnsureKernelsAsync();
        byte[] header = PngChunkWriter.BuildHeader(width, height, type, options);
        return await EncodePictureAsync(rgba, 0, width, width, height, type, options, header, output, start: 0, sequence: -1, last: true);
    }

    /// <summary>The file's samples are the input's: no conversion, no palette.</summary>
    private static bool IsPlain(PngSampleType type, PngEncodeOptions options) => type.ColorType != PngSampleType.Indexed && type.Depth == InputBytes(options) * 2;

    private static int InputBytes(PngEncodeOptions options) => options.InputFormat == PixelFormat.Rgba16 ? 8 : 4;

    private static void CheckPicture(int width, int height, PngEncodeOptions options)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException();
        if (options.CompressionLevel < 0 || options.CompressionLevel > DeflateGpu.LevelHuffmanOnly) throw new ArgumentOutOfRangeException(nameof(options), "CompressionLevel must be 0..4");
        bool depthFits = options.BitDepth switch
        {
            0 => true,
            1 or 2 or 4 => options.ColorMode is PngColorMode.Gray or PngColorMode.Palette,
            8 => options.ColorMode != PngColorMode.Smallest,
            16 => options.ColorMode is not (PngColorMode.Palette or PngColorMode.Smallest),
            _ => false,
        };
        if (!depthFits) throw new ArgumentOutOfRangeException(nameof(options), $"PNG has no {options.ColorMode} with a BitDepth of {options.BitDepth}.");
        if (options.MaxColors is < 1 or > ColorQuantizerGpu.MaxColours) throw new ArgumentOutOfRangeException(nameof(options), "MaxColors must be 1..256.");
        if (options.MaxColors is not null && options.ColorMode != PngColorMode.Palette) throw new ArgumentException("MaxColors needs the ColorMode Palette.", nameof(options));
        if (!Enum.IsDefined(options.Dither)) throw new ArgumentOutOfRangeException(nameof(options), "Unknown dither mode.");
        if (!(options.DotsPerInch >= 0 && options.DotsPerInch <= 50_000_000)) throw new ArgumentOutOfRangeException(nameof(options), "DotsPerInch must be 0 (none) or a density.");
        PngChunkWriter.CheckExtraChunks(options.ExtraChunks);
        CheckZlib(options);
        if ((long)width * height > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "image too large");
    }

    /// <summary>
    /// <paramref name="count"/> pictures from picture <paramref name="k"/> on, of <paramref name="bytes"/> bytes each in <paramref name="pictures"/>, as a view that starts
    /// at a multiple of 256 bytes (WebGPU binds nothing else), and the pixel in it where they begin.
    /// </summary>
    internal static (ArrayView1D<byte, Stride1D.Dense> View, int First) PicturesFrom(ArrayView1D<byte, Stride1D.Dense> pictures, int k, int count, long bytes, int bytesPerPixel)
    {
        long at = k * bytes, start = at & ~255L;
        return (pictures.SubView(start, at - start + count * bytes), (int)((at - start) / bytesPerPixel));
    }

    /// <summary>
    /// With <see cref="PngEncodeOptions.MaxColors"/>: the pictures in no more colours than that, their palette, and the options for them (8 bits a sample). Pictures that have
    /// no more come back as they are.
    /// </summary>
    private async Task<(ArrayView1D<byte, Stride1D.Dense> Pictures, PngEncodeOptions Options, int[]? Palette)> ReduceAsync(
        ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, PngEncodeOptions options)
    {
        if (options.MaxColors is not int most) return (pictures, options, null);
        if (options.BitDepth != 0) most = Math.Min(most, 1 << options.BitDepth);
        int inBpp = InputBytes(options), pixels = width * height;
        await Samples.EnsureKernelsAsync();
        var views = new List<(ArrayView1D<byte, Stride1D.Dense> View, int First)>();
        for (int k = 0; k < count; k++) views.Add(PicturesFrom(pictures, k, 1, (long)pixels * inBpp, inBpp));
        int[]? colours = await Samples.FindPaletteAsync(views, pixels, inBpp);
        if (colours is not null && colours.Length <= most) return (pictures, options, colours);

        var quantizer = _quantizer ??= new ColorQuantizerGpu(_accelerator);
        await quantizer.EnsureKernelsAsync(remap: true);
        await quantizer.FindPaletteAsync(views, pixels, inBpp, most);
        long bytes = (long)pixels * 4;
        var reduced = (_reduced ??= new StageBuffer<byte>(_accelerator)).Ensure(bytes * count).SubView(0, bytes * count);
        var drawn = new List<(ArrayView1D<byte, Stride1D.Dense> View, int First)>();
        for (int k = 0; k < count; k++)
        {
            var target = PicturesFrom(reduced, k, 1, bytes, 4);
            await quantizer.RemapAsync(views[k].View, views[k].First, width, height, inBpp, target.View, target.First, options.Dither);
            drawn.Add(target);
        }
        // (the colours in use, which can be fewer; Pack looks them up)
        colours = await Samples.FindPaletteAsync(drawn, pixels, 4) ?? throw new InvalidOperationException("The reduced picture has too many colours (internal error).");
        return (reduced, options with { InputFormat = PixelFormat.Rgba8 }, colours);
    }

    /// <summary>
    /// The colour type and depth of <paramref name="count"/> pictures: the options', or the smallest that holds all of them (one pass over the pixels for
    /// <see cref="PngColorMode.Auto"/>, up to three for <see cref="PngColorMode.Smallest"/>). <paramref name="palette"/>: their colours, if they are known.
    /// </summary>
    private async Task<PngSampleType> ChooseTypeAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, PngEncodeOptions options, int[]? palette)
    {
        int inBpp = InputBytes(options), pixels = width * height;
        int depth = options.BitDepth != 0 ? options.BitDepth : inBpp * 2;
        switch (options.ColorMode)
        {
            case PngColorMode.Rgba: return new PngSampleType(PngSampleType.Rgba, depth);
            case PngColorMode.Rgb: return new PngSampleType(PngSampleType.Rgb, depth);
            case PngColorMode.Gray: return new PngSampleType(PngSampleType.Gray, depth);
            case PngColorMode.GrayAlpha: return new PngSampleType(PngSampleType.GrayAlpha, depth);
        }

        var views = new List<(ArrayView1D<byte, Stride1D.Dense> View, int First)>();
        for (int k = 0; k < count; k++) views.Add(PicturesFrom(pictures, k, 1, (long)pixels * inBpp, inBpp));
        if (options.ColorMode == PngColorMode.Palette)
        {
            await Samples.EnsureKernelsAsync();
            int[] colours = palette ?? await Samples.FindPaletteAsync(views, pixels, inBpp)
                ?? throw new ArgumentException($"The picture has more than {PngSampleKernels.MaxColours} colours: no palette can hold them. MaxColors reduces it to one.", nameof(options));
            int needed = PngSampleType.DepthFor(colours.Length);
            if (options.BitDepth != 0 && options.BitDepth < needed)
                throw new ArgumentException($"{colours.Length} colours need {needed} bits, not {options.BitDepth}.", nameof(options));
            return new PngSampleType(PngSampleType.Indexed, options.BitDepth != 0 ? options.BitDepth : needed, colours);
        }
        if (options.ColorMode == PngColorMode.Smallest) return await SmallestTypeAsync(views, width, height, inBpp, options.Interlaced);

        var init = new int[PngEncMeta.Size];
        init[PngEncMeta.Opaque] = 1;
        init[PngEncMeta.Gray] = 1;
        init[PngEncMeta.InputBytesPerPixel] = inBpp;
        _meta.View.SubView(0, init.Length).CopyFromCPU(ref init[0], init.Length);
        foreach (var (view, first) in views)
        {
            _kernels.Analyze(view, _meta.View, first, pixels);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        var flags = await _meta.View.SubView(0, 2).CopyToHostAsync();
        return new PngSampleType(DirectType(flags[PngEncMeta.Gray] != 0, flags[PngEncMeta.Opaque] != 0), depth);
    }

    private static int DirectType(bool gray, bool opaque) => gray ? (opaque ? PngSampleType.Gray : PngSampleType.GrayAlpha) : opaque ? PngSampleType.Rgb : PngSampleType.Rgba;

    /// <summary>
    /// The exact type with the fewest bytes before compression: gray of 1 to 8 bits, gray of 8 bits or RGB with one transparent colour, a palette, gray + alpha or RGBA;
    /// 16 bits only if a sample needs them.
    /// </summary>
    private async Task<PngSampleType> SmallestTypeAsync(IReadOnlyList<(ArrayView1D<byte, Stride1D.Dense> View, int First)> views, int width, int height, int inBpp, bool interlaced)
    {
        await Samples.EnsureKernelsAsync();
        int pixels = width * height;
        var (flags, key) = await Samples.ScanAsync(views, pixels, inBpp);
        bool gray = flags[PngSampleKernels.IsGray] != 0, opaque = flags[PngSampleKernels.Opaque] != 0;
        if (flags[PngSampleKernels.FitsEight] == 0) return new PngSampleType(DirectType(gray, opaque), 16);
        if (flags[PngSampleKernels.KeyIsFree] == 0) key = -1;

        var direct = new PngSampleType(DirectType(gray, opaque || key >= 0), 8, Key: key);
        // (gray of fewer bits with a transparent colour is in the format, but Pillow 12 and ffmpeg 8 show such files wrong: a palette does it with as few bits)
        if (direct.ColorType == PngSampleType.Gray && key < 0)
            direct = direct with { Depth = flags[PngSampleKernels.FitsOne] != 0 ? 1 : flags[PngSampleKernels.FitsTwo] != 0 ? 2 : flags[PngSampleKernels.FitsFour] != 0 ? 4 : 8 };
        if (direct.BitsPerPixel == 1) return direct;
        int[]? colours = await Samples.FindPaletteAsync(views, pixels, inBpp);
        if (colours is null) return direct;
        var indexed = new PngSampleType(PngSampleType.Indexed, PngSampleType.DepthFor(colours.Length), colours);
        long Bytes(PngSampleType type)
        {
            PassesOf(width, height, type.BitsPerPixel, interlaced, out long total);
            return total * views.Count + type.ChunkBytes;
        }
        return Bytes(indexed) < Bytes(direct) ? indexed : direct;
    }

    /// <summary>
    /// One picture of the file into <paramref name="output"/> at <paramref name="start"/>: <paramref name="header"/> (small chunks the host made), then its data as IDAT
    /// chunks, or as fdAT chunks numbered from <paramref name="sequence"/> on when that is not -1, then IEND after the <paramref name="last"/> picture. The picture is
    /// <paramref name="width"/> x <paramref name="height"/> pixels from pixel <paramref name="first"/> of <paramref name="rgba"/> on, <paramref name="stride"/> pixels
    /// from row to row. Returns where the file goes on.
    /// </summary>
    private async Task<int> EncodePictureAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int first, int stride, int width, int height, PngSampleType type, PngEncodeOptions options,
        byte[] header, ArrayView1D<byte, Stride1D.Dense> output, int start, int sequence, bool last)
    {
        int inBpp = InputBytes(options);
        var passes = PassesOf(width, height, type.BitsPerPixel, options.Interlaced, out long filteredL);
        if (filteredL > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "image too large");
        int filteredLen = (int)filteredL;

        // ---- header blob: tiny host-built metadata ----
        _header.Ensure(header.Length);
        DeviceTransfer.Upload(_header.View, header);

        // Filters compare samples that lie next to each other; the numbers of a palette and packed samples say nothing to each other (libpng's rule too).
        bool plain = IsPlain(type, options);
        bool numbers = type.ColorType == PngSampleType.Indexed || type.Depth < 8;
        var filter = options.Filter == PngFilterMode.Adaptive && numbers ? PngFilterMode.None : options.Filter;
        bool adaptive = filter == PngFilterMode.Adaptive;

        var meta = new int[passes.Count * PngEncMeta.Size];
        long costs = 1;
        for (int p = 0; p < passes.Count; p++)
        {
            var pass = passes[p];
            var m = meta.AsSpan(p * PngEncMeta.Size, PngEncMeta.Size);
            m[PngEncMeta.ColorType] = type.ColorType;
            m[PngEncMeta.BitDepth] = type.Depth;
            m[PngEncMeta.Channels] = type.Channels;
            m[PngEncMeta.PaletteCount] = type.Palette?.Length ?? 0;
            m[PngEncMeta.FilterBpp] = Math.Max(1, type.BitsPerPixel / 8);
            m[PngEncMeta.InputBytesPerPixel] = inBpp;
            m[PngEncMeta.FilterMode] = (int)filter;
            m[PngEncMeta.HeaderLength] = header.Length;
            m[PngEncMeta.SourceFirst] = first;
            m[PngEncMeta.SourceStride] = stride;
            m[PngEncMeta.Start] = start;
            m[PngEncMeta.Sequence] = sequence;
            m[PngEncMeta.Last] = last ? 1 : 0;
            m[PngEncMeta.Width] = pass.Width;
            m[PngEncMeta.Height] = pass.Height;
            m[PngEncMeta.RowBytes] = pass.RowBytes;
            m[PngEncMeta.RawStart] = (int)pass.Start;
            m[PngEncMeta.PassX] = pass.X;
            m[PngEncMeta.PassY] = pass.Y;
            m[PngEncMeta.PassDx] = pass.Dx;
            m[PngEncMeta.PassDy] = pass.Dy;
            int filterSegments = PngEncodeKernels.FilterSegments(pass.RowBytes);
            m[PngEncMeta.FilterSegments] = filterSegments;
            if (adaptive) costs = Math.Max(costs, (long)pass.Height * filterSegments * 5);
        }
        _meta.View.SubView(0, meta.Length).CopyFromCPU(ref meta[0], meta.Length);

        _raw.Ensure(filteredL);
        _filtered.Ensure(filteredL);
        _filterCosts.Ensure(costs);
        for (int p = 0; p < passes.Count; p++)
        {
            var pass = passes[p];
            var m = _meta.View.SubView(p * PngEncMeta.Size, PngEncMeta.Size);
            if (plain) _kernels.Pack(rgba, _raw.View, m, pass.Width * pass.Height);
            else Samples.Pack(rgba, _raw.View, m, pass.Height * (pass.RowBytes + 1));
            _kernels.Filter(_raw.View, _filtered.View, _filterCosts.View, m, pass.Height, pass.RowBytes, adaptive);
        }

        if (options.Zlib is { } zlib) return await WriteZlibAsync(filteredLen, zlib, header, output, start, sequence, last);

        var runner = GetRunner(options.BlockSize);
        runner.ParseCompareBudget = ParseCompareBudget;
        runner.SerialParse = SerialParse;
        int blocks = DeflateBlockRunner.BlocksFor(filteredLen, options.BlockSize);
        int piecesPerChunk = PngEncodeKernels.MaxCrcPiecesPerChunk(options.BlockSize);
        _layout.Ensure(blocks + 1);
        _crcPieces.Ensure((long)blocks * piecesPerChunk);
        await runner.RunAsync(_filtered.View, filteredLen, options.CompressionLevel);
        _kernels.Layout(runner.Res, runner.Prm, _layout.View, _meta.View, blocks);
        _kernels.Frame(runner.Slots, _header.View, header.Length, output, runner.Res, _layout.View, runner.Prm,
            _crcTable.View, _crcPieces.View, _meta.View, blocks, (int)runner.SlotBytes, piecesPerChunk, start, sequence >= 0);
        await _accelerator.SynchronizeAsync();

        int total = (await _meta.View.SubView(PngEncMeta.Total, 1).CopyToHostAsync())[0];
        if (total < 0) throw new InvalidOperationException("PNG encode overflowed a block slot (internal error).");
        return total;
    }

    // ------------------------------------------------------------------
    // Managed / TypedArray overloads
    // ------------------------------------------------------------------

    /// <summary>Encode managed RGBA pixels; returns the PNG as a managed array (a terminal CPU sink).</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        int inBpp = options.InputFormat == PixelFormat.Rgba16 ? 8 : 4;
        long need = (long)width * height * inBpp;
        if (rgba.Length < need) throw new ArgumentException($"rgba must hold {need} bytes.", nameof(rgba));
        _stageIn.Ensure(need);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)need));
        _stageOut.Ensure(GetMaxEncodedSize(width, height, options));
        int n = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, n);
    }

    /// <summary>Encode RGBA pixels held in a JS typed array (browser accelerators only); returns the PNG as a JS <see cref="Uint8Array"/>.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, PngEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        options ??= new PngEncodeOptions();
        _stageIn.Ensure(rgba.ByteLength);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        _stageOut.Ensure(GetMaxEncodedSize(width, height, options));
        int n = await EncodeAsync(_stageIn.View, width, height, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, n);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        foreach (var r in _runners.Values) r.Dispose();
        _runners.Clear();
        _meta.Dispose();
        _crcTable.Dispose();
        _raw.Dispose();
        _filtered.Dispose();
        _header.Dispose();
        _layout.Dispose();
        _filterCosts.Dispose();
        _crcPieces.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _boxes?.Dispose();
        _samples?.Dispose();
        _quantizer?.Dispose();
        _deflate?.Dispose();
        _checksum?.Dispose();
        _reduced?.Dispose();
    }
}

/// <summary>Builds the small host-side PNG chunks (signature, IHDR, text chunks) and reads text chunks back.</summary>
public static class PngChunkWriter
{
    private static readonly uint[] CrcTable = Crc32Gpu.BuildTable();

    /// <summary>CRC-32 of a short byte span (metadata chunks only).</summary>
    internal static uint Crc32(ReadOnlySpan<byte> data)
    {
        uint c = Crc32Gpu.Seed;
        foreach (byte b in data) c = CrcTable[(int)((c ^ b) & 0xFF)] ^ (c >> 8);
        return Crc32Gpu.Finish(c);
    }

    private static void AppendChunk(List<byte> dst, string type, ReadOnlySpan<byte> data)
    {
        var body = new byte[4 + data.Length];
        for (int i = 0; i < 4; i++) body[i] = (byte)type[i];
        data.CopyTo(body.AsSpan(4));
        uint len = (uint)data.Length;
        dst.Add((byte)(len >> 24)); dst.Add((byte)(len >> 16)); dst.Add((byte)(len >> 8)); dst.Add((byte)len);
        dst.AddRange(body);
        uint crc = Crc32(body);
        dst.Add((byte)(crc >> 24)); dst.Add((byte)(crc >> 16)); dst.Add((byte)(crc >> 8)); dst.Add((byte)crc);
    }

    private static bool IsLatin1(string s)
    {
        foreach (char ch in s) if (ch > 0xFF) return false;
        return true;
    }

    private static void ValidateKeyword(string keyword)
    {
        if (string.IsNullOrEmpty(keyword) || keyword.Length > 79)
            throw new ArgumentException("A PNG text keyword must be 1..79 characters.");
        foreach (char ch in keyword)
        {
            bool ok = (ch >= 32 && ch <= 126) || (ch >= 161 && ch <= 255);
            if (!ok) throw new ArgumentException($"PNG text keyword '{keyword}' has a character outside Latin-1 printable.");
        }
        if (keyword[0] == ' ' || keyword[^1] == ' ' || keyword.Contains("  "))
            throw new ArgumentException($"PNG text keyword '{keyword}' has leading, trailing or consecutive spaces.");
    }

    private static byte[] BuildTextData(string keyword, string text, out string type)
    {
        ValidateKeyword(keyword);
        var data = new List<byte>();
        foreach (char ch in keyword) data.Add((byte)ch);
        data.Add(0);
        if (IsLatin1(text))
        {
            type = "tEXt";
            foreach (char ch in text) data.Add((byte)ch);
        }
        else
        {
            type = "iTXt";
            data.Add(0);   // compression flag: uncompressed
            data.Add(0);   // compression method
            data.Add(0);   // language tag (empty)
            data.Add(0);   // translated keyword (empty)
            data.AddRange(Encoding.UTF8.GetBytes(text));
        }
        return data.ToArray();
    }

    /// <summary>Total bytes of the text and metadata chunks the options ask for.</summary>
    internal static long MetadataSize(PngEncodeOptions options)
    {
        CheckExtraChunks(options.ExtraChunks);
        var dst = new List<byte>();
        AppendMetadata(dst, options);
        AppendAfterPalette(dst, options);
        return dst.Count;
    }

    // Chunks that stand behind PLTE; every other one may stand before it, and the colour ones must (PNG specification, chunk ordering rules).
    private static bool GoesBehindPalette(string type) => type is "bKGD" or "hIST";

    /// <summary>Checks the options' own chunks: a type this encoder writes itself, or one the format does not know how to skip, would spoil the file.</summary>
    internal static void CheckExtraChunks(IReadOnlyList<(string Type, byte[] Data)>? chunks)
    {
        if (chunks is null) return;
        foreach (var (type, data) in chunks)
        {
            if (type is null || type.Length != 4 || !type.All(char.IsAsciiLetter)) throw new ArgumentException($"'{type}' is not a chunk type: four letters.");
            if (char.IsAsciiLetterUpper(type[0]) || type is "tRNS" or "acTL" or "fcTL" or "fdAT") throw new ArgumentException($"A caller cannot add {type}: it is a critical chunk, or one the encoder writes itself.");
            if (char.IsAsciiLetterLower(type[2])) throw new ArgumentException($"'{type}' is not a chunk type: the third letter must be a capital.");
            ArgumentNullException.ThrowIfNull(data);
        }
    }

    /// <summary>The chunks in front of the palette: colour profile, density, EXIF, and the caller's.</summary>
    private static void AppendMetadata(List<byte> dst, PngEncodeOptions o)
    {
        if (o.IccProfile is { Length: > 0 } icc)
        {
            using var data = new MemoryStream();
            data.Write("ICC Profile\0\0"u8);   // name, and the compression method (zlib)
            using (var z = new System.IO.Compression.ZLibStream(data, System.IO.Compression.CompressionLevel.SmallestSize, leaveOpen: true)) z.Write(icc);
            AppendChunk(dst, "iCCP", data.ToArray());
        }
        if (o.DotsPerInch > 0)
        {
            var phys = new byte[9];
            int perMeter = checked((int)Math.Round(o.DotsPerInch / 0.0254, MidpointRounding.AwayFromZero));
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(phys, perMeter);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(phys.AsSpan(4), perMeter);
            phys[8] = 1;   // the unit is the metre
            AppendChunk(dst, "pHYs", phys);
        }
        if (o.Exif is { Length: > 0 } exif)
            AppendChunk(dst, "eXIf", exif.AsSpan().StartsWith("Exif\0\0"u8) ? exif.AsSpan(6) : exif);
        foreach (var (type, data) in o.ExtraChunks ?? System.Array.Empty<(string, byte[])>())
            if (!GoesBehindPalette(type)) AppendChunk(dst, type, data);
    }

    /// <summary>The chunks behind the palette: the caller's that belong there, XMP and text.</summary>
    private static void AppendAfterPalette(List<byte> dst, PngEncodeOptions o)
    {
        foreach (var (type, data) in o.ExtraChunks ?? System.Array.Empty<(string, byte[])>())
            if (GoesBehindPalette(type)) AppendChunk(dst, type, data);
        if (o.Xmp is { Length: > 0 } xmp)
        {
            var data = new List<byte>(Encoding.ASCII.GetBytes(XmpKeyword));
            data.AddRange(new byte[5]);   // the keyword's end; not compressed, method; no language, no translated keyword
            data.AddRange(xmp);
            AppendChunk(dst, "iTXt", data.ToArray());
        }
        foreach (var kv in o.TextChunks ?? new Dictionary<string, string>())
        {
            var data = BuildTextData(kv.Key, kv.Value, out var type);
            AppendChunk(dst, type, data);
        }
    }

    /// <summary>The keyword of the iTXt chunk that holds an XMP packet.</summary>
    internal const string XmpKeyword = "XML:com.adobe.xmp";

    /// <summary>An fcTL chunk: the frame after it, its rectangle on the canvas, how long it is shown and how it is drawn.</summary>
    internal static byte[] FrameControl(int sequence, int width, int height, int x, int y, int delayMs, FrameDispose dispose, FrameBlend blend)
    {
        // the time is a fraction of two 16-bit numbers
        int numerator = delayMs, denominator = 1000;
        if (delayMs > 65535)
        {
            numerator = Math.Min(65535, (delayMs + 5) / 10);
            denominator = 100;
        }
        var data = new byte[26];
        var span = data.AsSpan();
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(span, sequence);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(span[4..], width);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(span[8..], height);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(span[12..], x);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(span[16..], y);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16BigEndian(span[20..], (ushort)numerator);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16BigEndian(span[22..], (ushort)denominator);
        data[24] = (byte)dispose;
        data[25] = (byte)blend;
        var dst = new List<byte>();
        AppendChunk(dst, "fcTL", data);
        return dst.ToArray();
    }

    /// <summary>
    /// What stands before the first picture's data: signature, IHDR, acTL (for an animation of <paramref name="frames"/> frames), metadata, palette, transparency, text.
    /// </summary>
    internal static byte[] BuildHeader(int width, int height, PngSampleType sampleType, PngEncodeOptions options, int frames = 0)
    {
        var dst = new List<byte> { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
        var ihdr = new byte[13];
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(ihdr, width);
        System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(ihdr.AsSpan(4), height);
        ihdr[8] = (byte)sampleType.Depth;
        ihdr[9] = (byte)sampleType.ColorType;
        ihdr[12] = (byte)(options.Interlaced ? 1 : 0);
        AppendChunk(dst, "IHDR", ihdr);
        if (frames > 0)
        {
            var actl = new byte[8];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(actl, frames);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(actl.AsSpan(4), options.LoopCount);
            AppendChunk(dst, "acTL", actl);
        }
        AppendMetadata(dst, options);
        if (sampleType.Palette is { } palette)
        {
            AppendChunk(dst, "PLTE", palette.SelectMany(c => new[] { (byte)(c >> 16), (byte)(c >> 8), (byte)c }).ToArray());
            int transparent = sampleType.TransparentEntries;
            if (transparent > 0) AppendChunk(dst, "tRNS", palette.Take(transparent).Select(c => (byte)((uint)c >> 24)).ToArray());
        }
        else if (sampleType.Key >= 0)
        {
            // 16 bits a sample, of which the file's depth counts
            int key = sampleType.Key, max = (1 << sampleType.Depth) - 1;
            AppendChunk(dst, "tRNS", sampleType.ColorType == PngSampleType.Gray
                ? new byte[] { 0, (byte)((key & 0xFF) * max / 255) }   // (exact: the level is one of the depth's)
                : new byte[] { 0, (byte)(key >> 16), 0, (byte)(key >> 8), 0, (byte)key });
        }
        AppendAfterPalette(dst, options);
        return dst.ToArray();
    }
}

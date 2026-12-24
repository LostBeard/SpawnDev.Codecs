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
// Input is RGBA8 (PixelFormat.Rgba8) or RGBA16 (little-endian, PixelFormat.Rgba16 -> 16-bit PNG). Interlaced (Adam7)
// output and palette reduction are not produced yet.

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
}

/// <summary>Scanline filter selection.</summary>
public enum PngFilterMode
{
    /// <summary>Per row, the filter with the smallest sum of absolute differences (libpng's heuristic).</summary>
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
public sealed class PngEncodeOptions
{
    /// <summary>0 = stored, 1 = fast, 2 = default, 3 = best (lazy matching).</summary>
    public int CompressionLevel { get; init; } = 2;
    /// <summary>Colour type selection.</summary>
    public PngColorMode ColorMode { get; init; } = PngColorMode.Auto;
    /// <summary>Scanline filtering.</summary>
    public PngFilterMode Filter { get; init; } = PngFilterMode.Adaptive;
    /// <summary>Input pixel layout.</summary>
    public PixelFormat InputFormat { get; init; } = PixelFormat.Rgba8;
    /// <summary>
    /// Text chunks (keyword to text), e.g. ComfyUI's "prompt" and "workflow". Latin-1 text becomes tEXt, anything else iTXt (UTF-8).
    /// They are small host-built metadata chunks (including their CRC-32); the pixel data never touches the host.
    /// </summary>
    public IReadOnlyDictionary<string, string>? TextChunks { get; init; }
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
        _meta = accelerator.Allocate1D<int>(PngEncMeta.Size);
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

    // ------------------------------------------------------------------
    // Sizing
    // ------------------------------------------------------------------

    private static (int channels, int colorType) ModeToType(PngColorMode mode) => mode switch
    {
        PngColorMode.Rgb => (3, 2),
        PngColorMode.Gray => (1, 0),
        PngColorMode.GrayAlpha => (2, 4),
        _ => (4, 6),
    };

    /// <summary>Upper bound of the encoded size; the output view of the ArrayView1D overload must be at least this long.</summary>
    public static long GetMaxEncodedSize(int width, int height, PngEncodeOptions? options = null)
    {
        options ??= new PngEncodeOptions();
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException();
        int depthBytes = options.InputFormat == PixelFormat.Rgba16 ? 2 : 1;
        long rowBytes = (long)width * 4 * depthBytes;          // RGBA is the widest colour type
        long filtered = (long)height * (rowBytes + 1);
        long blocks = DeflateBlockRunner.BlocksFor((int)Math.Min(filtered, int.MaxValue), options.BlockSize);
        long header = HeaderFixedBytes + (options.TextChunks is null ? 0 : PngChunkWriter.TextChunksSize(options.TextChunks));
        return header + blocks * (12 + DeflateGpu.MaxBlockOutput(options.BlockSize)) + 6 + 12 + 16;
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

        var (channels, colorType) = await ChooseTypeAsync(rgba, width, height, 1, options);
        byte[] header = PngChunkWriter.BuildHeader(width, height, inBpp * 2, colorType, options.TextChunks);
        return await EncodePictureAsync(rgba, 0, width, width, height, channels, colorType, options, header, output, start: 0, sequence: -1, last: true);
    }

    private static int InputBytes(PngEncodeOptions options) => options.InputFormat == PixelFormat.Rgba16 ? 8 : 4;

    private static void CheckPicture(int width, int height, PngEncodeOptions options)
    {
        if (width <= 0 || height <= 0) throw new ArgumentOutOfRangeException();
        if (options.CompressionLevel < 0 || options.CompressionLevel > 3) throw new ArgumentOutOfRangeException(nameof(options), "CompressionLevel must be 0..3");
        if ((long)width * height > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "image too large");
    }

    /// <summary>
    /// <paramref name="count"/> pictures from picture <paramref name="k"/> on, of <paramref name="bytes"/> bytes each in <paramref name="pictures"/>, as a view that starts
    /// at a multiple of 256 bytes (WebGPU binds nothing else), and the pixel in it where they begin.
    /// </summary>
    private static (ArrayView1D<byte, Stride1D.Dense> View, int First) PicturesFrom(ArrayView1D<byte, Stride1D.Dense> pictures, int k, int count, long bytes, int bytesPerPixel)
    {
        long at = k * bytes, start = at & ~255L;
        return (pictures.SubView(start, at - start + count * bytes), (int)((at - start) / bytesPerPixel));
    }

    /// <summary>The colour type of <paramref name="count"/> pictures: the options', or the smallest one that holds all of them (one pass over the pixels).</summary>
    private async Task<(int Channels, int ColorType)> ChooseTypeAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, PngEncodeOptions options)
    {
        if (options.ColorMode != PngColorMode.Auto) return ModeToType(options.ColorMode);
        int inBpp = InputBytes(options), pixels = width * height;
        var init = new int[PngEncMeta.Size];
        init[PngEncMeta.Opaque] = 1;
        init[PngEncMeta.Gray] = 1;
        init[PngEncMeta.InputBytesPerPixel] = inBpp;
        _meta.View.CopyFromCPU(ref init[0], init.Length);
        for (int k = 0; k < count; k++)
        {
            var (view, first) = PicturesFrom(pictures, k, 1, (long)pixels * inBpp, inBpp);
            _kernels.Analyze(view, _meta.View, first, pixels);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        var flags = await _meta.View.SubView(0, 2).CopyToHostAsync();
        bool opaque = flags[PngEncMeta.Opaque] != 0;
        bool gray = flags[PngEncMeta.Gray] != 0;
        return gray ? (opaque ? (1, 0) : (2, 4)) : (opaque ? (3, 2) : (4, 6));
    }

    /// <summary>
    /// One picture of the file into <paramref name="output"/> at <paramref name="start"/>: <paramref name="header"/> (small chunks the host made), then its data as IDAT
    /// chunks, or as fdAT chunks numbered from <paramref name="sequence"/> on when that is not -1, then IEND after the <paramref name="last"/> picture. The picture is
    /// <paramref name="width"/> x <paramref name="height"/> pixels from pixel <paramref name="first"/> of <paramref name="rgba"/> on, <paramref name="stride"/> pixels
    /// from row to row. Returns where the file goes on.
    /// </summary>
    private async Task<int> EncodePictureAsync(
        ArrayView1D<byte, Stride1D.Dense> rgba, int first, int stride, int width, int height, int channels, int colorType, PngEncodeOptions options,
        byte[] header, ArrayView1D<byte, Stride1D.Dense> output, int start, int sequence, bool last)
    {
        int inBpp = InputBytes(options);
        int pixels = width * height;
        int depth = inBpp * 2;
        long rowBytesL = (long)width * channels * (depth / 8);
        long filteredL = (long)height * (rowBytesL + 1);
        if (filteredL > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "image too large");
        int rowBytes = (int)rowBytesL;
        int filteredLen = (int)filteredL;

        // ---- header blob: tiny host-built metadata ----
        _header.Ensure(header.Length);
        DeviceTransfer.Upload(_header.View, header);

        var meta = new int[PngEncMeta.Size];
        meta[PngEncMeta.ColorType] = colorType;
        meta[PngEncMeta.BitDepth] = depth;
        meta[PngEncMeta.Channels] = channels;
        meta[PngEncMeta.RowBytes] = rowBytes;
        meta[PngEncMeta.InputBytesPerPixel] = inBpp;
        meta[PngEncMeta.Width] = width;
        meta[PngEncMeta.Height] = height;
        meta[PngEncMeta.FilterMode] = (int)options.Filter;
        meta[PngEncMeta.HeaderLength] = header.Length;
        meta[PngEncMeta.SourceFirst] = first;
        meta[PngEncMeta.SourceStride] = stride;
        meta[PngEncMeta.Start] = start;
        meta[PngEncMeta.Sequence] = sequence;
        meta[PngEncMeta.Last] = last ? 1 : 0;
        int filterSegments = PngEncodeKernels.FilterSegments(rowBytes);
        meta[PngEncMeta.FilterSegments] = filterSegments;
        _meta.View.CopyFromCPU(ref meta[0], meta.Length);

        bool adaptive = options.Filter == PngFilterMode.Adaptive;
        _raw.Ensure(filteredL);
        _filtered.Ensure(filteredL);
        _filterCosts.Ensure(adaptive ? (long)height * filterSegments * 5 : 1);
        _kernels.Pack(rgba, _raw.View, _meta.View, pixels);
        _kernels.Filter(_raw.View, _filtered.View, _filterCosts.View, _meta.View, height, rowBytes, adaptive);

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

    /// <summary>Total bytes the chunks for <paramref name="chunks"/> take.</summary>
    internal static long TextChunksSize(IReadOnlyDictionary<string, string> chunks)
    {
        long total = 0;
        foreach (var kv in chunks)
            total += 12 + BuildTextData(kv.Key, kv.Value, out _).Length;
        return total;
    }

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

    /// <summary>PNG signature + IHDR + (for an animation of <paramref name="frames"/> frames) acTL + the text chunks.</summary>
    internal static byte[] BuildHeader(int width, int height, int depth, int colorType, IReadOnlyDictionary<string, string>? text, int frames = 0, int plays = 0)
    {
        var dst = new List<byte> { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A };
        var ihdr = new byte[13];
        ihdr[0] = (byte)(width >> 24); ihdr[1] = (byte)(width >> 16); ihdr[2] = (byte)(width >> 8); ihdr[3] = (byte)width;
        ihdr[4] = (byte)(height >> 24); ihdr[5] = (byte)(height >> 16); ihdr[6] = (byte)(height >> 8); ihdr[7] = (byte)height;
        ihdr[8] = (byte)depth;
        ihdr[9] = (byte)colorType;
        AppendChunk(dst, "IHDR", ihdr);
        if (frames > 0)
        {
            var actl = new byte[8];
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(actl, frames);
            System.Buffers.Binary.BinaryPrimitives.WriteInt32BigEndian(actl.AsSpan(4), plays);
            AppendChunk(dst, "acTL", actl);
        }
        if (text is not null)
        {
            foreach (var kv in text)
            {
                var data = BuildTextData(kv.Key, kv.Value, out var type);
                AppendChunk(dst, type, data);
            }
        }
        return dst.ToArray();
    }
}

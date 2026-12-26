// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BCn texture block encoder on the accelerator: RGBA8 to BC1, BC2, BC3, BC4, BC5 and BC7 blocks, RGBA16F to BC6H (Bc6hEncoderGpu).
// BC1, BC3, BC4 and BC5 blocks are the ones etcpak writes (its
// portable DXTC compressors, ProcessDxtc.cpp, the paths the etcpak 0.9.15 Windows wheel runs: its BC4 blocks match this
// arithmetic 256 / 256, the SSE4.1 variant's 246 / 256; BSD 3-clause, see NOTICE.md):
//   colour (BC1, BC3's colour): a block whose pixels agree in their 5:6:5 bits is solid (c0 = 0, c1 = the colour, every
//     index 1). Otherwise the per-channel min / max, the summed RGB range picks a reciprocal (EtcpakDxtcTables.DivTable),
//     every pixel's summed distance from the min times it, >> 16, is its position 0..3 between min and max; the endpoints
//     are min / max moved in by range / 16 per channel (c0 = max, c1 = min, 5:6:5 by truncation) and positions map to
//     indices {1, 3, 2, 0}. Alpha takes no part (BC1 keeps no alpha; BC3 codes it apart).
//   one channel (BC3 alpha, BC4 red, BC5 red and green): solid -> (v, 0, indices 0); else a0 = max, a1 = min, position
//     ((v - min) * ((8 << 13) / (1 + max - min))) >> 13 mapped to indices {1, 7, 6, 5, 4, 3, 2, 0}.
//   BC2: the colour of BC3, 16 alphas rounded to 4 bits. The signed one-channel blocks: the same positions, from -127 up.
//   BC1 with transparent pixels: a block without any is BC1's. Otherwise the opaque pixels alone give min and max, c0 is the
//     min (not above c1: three colours, index 3 transparent), and a pixel's distance from the min rounds to c0, half way or c1.
// Pixels outside the picture (a size that is not a multiple of 4) repeat the nearest edge pixel. One thread per output
// 32-bit word (it encodes its block, or the half of it the word belongs to, and writes its 4 bytes), so the kernel also
// runs where a thread may store only its own elements (WebGL). Nothing returns to the host.
// BC7 is bc7enc's search (the copy etcpak builds for compress_bc7), in Bc7EncoderGpu; BC6H is in Bc6hEncoderGpu.
// With BcnEncodeOptions BC1 to BC5 are rgbcx's blocks at its levels 0 to 18, in RgbcxEncoderGpu.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>Encodes RGBA8 pictures (BC6H: RGBA16F) to BCn texture blocks on an ILGPU accelerator.</summary>
public sealed class BcnEncoderGpu : IDisposable
{
    private const int DivBase = 0, TableInts = DivBase + 766;

    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;
    // Loaded on first use: awaited by WarmUpAsync and the async overloads; the synchronous Encode loads synchronously
    // when nothing has loaded it yet.
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int>? _encode;
    private Task? _kernelsLoad;
    private readonly StageBuffer<byte> _stageIn;
    private readonly StageBuffer<byte> _stageOut;
    private readonly Accelerator _accelerator;
    private Bc7EncoderGpu? _bc7;
    private Bc7EncoderGpu Bc7 => _bc7 ??= new Bc7EncoderGpu(_accelerator) { Wave = _wave == RgbcxEncoderGpu.DefaultWave ? null : _wave };
    private static readonly Bc7EncodeOptions Bc7Default = new();
    private Bc7AllModesEncoderGpu? _bc7AllModes;
    private Bc7AllModesEncoderGpu Bc7AllModes => _bc7AllModes ??= new Bc7AllModesEncoderGpu(_accelerator) { Wave = _wave == RgbcxEncoderGpu.DefaultWave ? null : _wave };
    private Bc6hEncoderGpu? _bc6h;
    private RgbcxEncoderGpu? _rgbcx;
    private readonly int _wave;
    private readonly StageBuffer<uint> _stageHalf;

    /// <summary>Upload etcpak's division table (the kernels compile on first use, or in <see cref="WarmUpAsync"/>).</summary>
    public BcnEncoderGpu(Accelerator accelerator) : this(accelerator, RgbcxEncoderGpu.DefaultWave) { }

    /// <summary>For tests: <paramref name="wave"/> blocks a launch with options (<see cref="BcnEncodeOptions"/> and the two for BC7).</summary>
    internal BcnEncoderGpu(Accelerator accelerator, int wave)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _wave = wave;
        _tables = accelerator.Allocate1D<int>(TableInts);
        var t = new int[TableInts];
        for (int i = 0; i < 766; i++) t[DivBase + i] = EtcpakDxtcTables.DivTable[i];
        _tables.View.CopyFromCPU(t);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _stageHalf = new StageBuffer<uint>(accelerator);
    }

    /// <summary>
    /// Compile and load the kernels of <paramref name="formats"/> (all when empty), awaited: on browser backends each compile
    /// yields to the event loop first and WebGPU builds its pipelines asynchronously. Call it early in a browser, before
    /// the synchronous <see cref="Encode"/>, which would otherwise compile on the page's thread.
    /// </summary>
    public async Task WarmUpAsync(params BcnFormat[] formats)
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        bool all = formats.Length == 0;
        if (all || formats.Any(f => f != BcnFormat.Bc7 && !IsHalf(f))) await EnsureBcnKernelAsync();
        if (all || formats.Contains(BcnFormat.Bc7)) await Bc7.WarmUpAsync(Bc7Default);
        if (all || formats.Any(IsHalf)) await (_bc6h ??= new Bc6hEncoderGpu(_accelerator)).WarmUpAsync();
    }

    /// <summary><inheritdoc cref="WarmUpAsync(BcnFormat[])"/> These are the ones that encoding with <paramref name="options"/> needs (BC1 to BC5).</summary>
    public async Task WarmUpAsync(BcnEncodeOptions options, params BcnFormat[] formats)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (formats.Length == 0) formats = new[] { BcnFormat.Bc1, BcnFormat.Bc3, BcnFormat.Bc4, BcnFormat.Bc5 };
        foreach (var format in formats) options.Validate(format);
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);
        await (_rgbcx ??= new RgbcxEncoderGpu(_accelerator, _wave)).WarmUpAsync(formats, options);
    }

    /// <summary><inheritdoc cref="WarmUpAsync(BcnFormat[])"/> These are the ones that BC7 with <paramref name="options"/> needs.</summary>
    public Task WarmUpAsync(Bc7EncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        return Bc7.WarmUpAsync(options);
    }

    /// <summary><inheritdoc cref="WarmUpAsync(BcnFormat[])"/> These are the ones that BC7 with <paramref name="options"/> needs.</summary>
    public Task WarmUpAsync(Bc7AllModesEncodeOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        return Bc7AllModes.WarmUpAsync(options);
    }

    private Task EnsureBcnKernelAsync()
    {
        if (_encode != null) return Task.CompletedTask;
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadBcnKernelAsync);
        return _kernelsLoad;
    }

    private async Task LoadBcnKernelAsync()
        => _encode = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int>(EncodeKernel);

    /// <summary>
    /// Queue the encode of <paramref name="rgba"/> (width x height pixels of 4 bytes, tightly packed) into
    /// <paramref name="blocks"/> (<see cref="BcnDecoderGpu.BlocksSize"/> bytes, row-major 4x4 blocks): every format but BC6H
    /// (<see cref="EncodeHalf"/>). The signed formats take signed bytes.
    /// </summary>
    public void Encode(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, BcnFormat format, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        Validate(format, width, height);
        if (rgba.Length < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        if (blocks.Length < size) throw new ArgumentException("blocks too short.", nameof(blocks));
        Launch(rgba, blocks, width, height, format, size);
    }

    /// <summary>
    /// Queue the encode of a picture into BC1 to BC5 blocks at the quality that <paramref name="options"/> ask for: rgbcx's blocks. The higher levels make many launches for a large
    /// picture; <see cref="EncodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, BcnFormat, BcnEncodeOptions, ArrayView1D{byte, Stride1D.Dense})"/> never has more than a few under way.
    /// </summary>
    public void Encode(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateLevels(rgba.Length, width, height, format, options, blocks.Length);
        (_rgbcx ??= new RgbcxEncoderGpu(_accelerator, _wave)).Encode(rgba, width, height, format, options, blocks);
    }

    /// <summary>
    /// Encode a picture into BC1 to BC5 blocks at the quality that <paramref name="options"/> ask for (rgbcx's blocks), from device memory to device memory. The last launches may still
    /// be under way when the task completes.
    /// </summary>
    public Task EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateLevels(rgba.Length, width, height, format, options, blocks.Length);
        return (_rgbcx ??= new RgbcxEncoderGpu(_accelerator, _wave)).EncodeAsync(rgba, width, height, format, options, blocks);
    }

    /// <summary>Encode a picture held by the host into BC1 to BC5 blocks at the quality that <paramref name="options"/> ask for; returns the blocks (rgbcx's).</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options)
    {
        ValidateLevels(rgba.Length, width, height, format, options, long.MaxValue);
        long n = 4L * width * height, size = BcnDecoderGpu.BlocksSize(format, width, height);
        _stageIn.Ensure(n);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)n));
        await EncodeAsync(_stageIn.View, width, height, format, options, _stageOut.View);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, size);
    }

    /// <summary>Encode a picture held in a browser TypedArray into BC1 to BC5 blocks at the quality that <paramref name="options"/> ask for; returns the blocks (rgbcx's).</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, BcnFormat format, BcnEncodeOptions options)
    {
        ValidateLevels(rgba.ByteLength, width, height, format, options, long.MaxValue);
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        _stageIn.Ensure(rgba.ByteLength);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        await EncodeAsync(_stageIn.View, width, height, format, options, _stageOut.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size);
    }

    private static void ValidateLevels(long rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, long blocks)
    {
        ArgumentNullException.ThrowIfNull(options);
        if (!Enum.IsDefined(format)) throw new ArgumentOutOfRangeException(nameof(format));
        options.Validate(format);
        Validate(format, width, height);
        if (rgba < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        if (blocks < BcnDecoderGpu.BlocksSize(format, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
    }

    /// <summary>
    /// Queue the encode of a picture into BC7 blocks as <paramref name="options"/> say: bc7enc's blocks. Large pictures take several launches;
    /// <see cref="EncodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, Bc7EncodeOptions, ArrayView1D{byte, Stride1D.Dense})"/> never has more than a few under way.
    /// </summary>
    public void Encode(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, Bc7EncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateBc7(rgba.Length, width, height, options, blocks.Length);
        Bc7.Encode(rgba, width, height, options, blocks);
    }

    /// <summary>
    /// Encode a picture into BC7 blocks as <paramref name="options"/> say (bc7enc's blocks), from device memory to device memory. The last launches may still be under way when the task
    /// completes.
    /// </summary>
    public Task EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, Bc7EncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateBc7(rgba.Length, width, height, options, blocks.Length);
        return Bc7.EncodeAsync(rgba, width, height, options, blocks);
    }

    /// <summary>Encode a picture held by the host into BC7 blocks as <paramref name="options"/> say; returns the blocks (bc7enc's).</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, Bc7EncodeOptions options)
    {
        ValidateBc7(rgba.Length, width, height, options, long.MaxValue);
        long n = 4L * width * height, size = BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height);
        _stageIn.Ensure(n);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)n));
        await EncodeAsync(_stageIn.View, width, height, options, _stageOut.View);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, size);
    }

    /// <summary>Encode a picture held in a browser TypedArray into BC7 blocks as <paramref name="options"/> say; returns the blocks (bc7enc's).</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, Bc7EncodeOptions options)
    {
        ValidateBc7(rgba.ByteLength, width, height, options, long.MaxValue);
        long size = BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height);
        _stageIn.Ensure(rgba.ByteLength);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        await EncodeAsync(_stageIn.View, width, height, options, _stageOut.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size);
    }

    private static void ValidateBc7(long rgba, int width, int height, Bc7EncodeOptions options, long blocks)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        Validate(BcnFormat.Bc7, width, height);
        if (rgba < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        if (blocks < BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
    }

    /// <summary>
    /// Queue the encode of a picture into BC7 blocks of all eight modes as <paramref name="options"/> say: bc7e's blocks. Large pictures take several launches;
    /// <see cref="EncodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, int, Bc7AllModesEncodeOptions, ArrayView1D{byte, Stride1D.Dense})"/> never has more than a few under way.
    /// </summary>
    public void Encode(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, Bc7AllModesEncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateBc7(rgba.Length, width, height, options, blocks.Length);
        Bc7AllModes.Encode(rgba, width, height, options, blocks);
    }

    /// <summary>
    /// Encode a picture into BC7 blocks of all eight modes as <paramref name="options"/> say (bc7e's blocks), from device memory to device memory. The last launches may still be under way when the task
    /// completes.
    /// </summary>
    public Task EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, Bc7AllModesEncodeOptions options, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateBc7(rgba.Length, width, height, options, blocks.Length);
        return Bc7AllModes.EncodeAsync(rgba, width, height, options, blocks);
    }

    /// <summary>Encode a picture held by the host into BC7 blocks of all eight modes as <paramref name="options"/> say; returns the blocks (bc7e's).</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, Bc7AllModesEncodeOptions options)
    {
        ValidateBc7(rgba.Length, width, height, options, long.MaxValue);
        long n = 4L * width * height, size = BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height);
        _stageIn.Ensure(n);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)n));
        await EncodeAsync(_stageIn.View, width, height, options, _stageOut.View);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, size);
    }

    /// <summary>Encode a picture held in a browser TypedArray into BC7 blocks of all eight modes as <paramref name="options"/> say; returns the blocks (bc7e's).</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, Bc7AllModesEncodeOptions options)
    {
        ValidateBc7(rgba.ByteLength, width, height, options, long.MaxValue);
        long size = BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height);
        _stageIn.Ensure(rgba.ByteLength);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        await EncodeAsync(_stageIn.View, width, height, options, _stageOut.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size);
    }

    private static void ValidateBc7(long rgba, int width, int height, Bc7AllModesEncodeOptions options, long blocks)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate();
        Validate(BcnFormat.Bc7, width, height);
        if (rgba < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        if (blocks < BcnDecoderGpu.BlocksSize(BcnFormat.Bc7, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
    }

    /// <summary>Encode a picture held by the host; returns the blocks.</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, BcnFormat format)
    {
        Validate(format, width, height);
        long n = 4L * width * height;
        if (rgba.Length < n) throw new ArgumentException("rgba too short.", nameof(rgba));
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        await WarmUpAsync(format);
        _stageIn.Ensure(n);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span.Slice(0, (int)n));
        Launch(_stageIn.View, _stageOut.View, width, height, format, size);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, size);
    }

    /// <summary>Encode a picture held in a browser TypedArray; returns the blocks as a Uint8Array.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, BcnFormat format)
    {
        Validate(format, width, height);
        if (rgba.ByteLength < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        await WarmUpAsync(format);
        _stageIn.Ensure(rgba.ByteLength);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        Launch(_stageIn.View, _stageOut.View, width, height, format, size);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size);
    }

    private static bool IsHalf(BcnFormat format) => format is BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned;

    /// <summary>
    /// Queue the encode of <paramref name="rgba16f"/> (width x height pixels of four 16-bit floats, two words each: red |
    /// green &lt;&lt; 16, blue | alpha &lt;&lt; 16, tightly packed) into BC6H <paramref name="blocks"/>
    /// (<see cref="BcnFormat.Bc6hUnsigned"/> or <see cref="BcnFormat.Bc6hSigned"/>). BC6H has no alpha; infinity becomes the
    /// largest 16-bit float, not-a-number 0, and the unsigned format makes 0 of what is below it.
    /// </summary>
    public void EncodeHalf(ArrayView1D<uint, Stride1D.Dense> rgba16f, int width, int height, BcnFormat format, ArrayView1D<byte, Stride1D.Dense> blocks)
    {
        ValidateHalf(format, width, height);
        if (rgba16f.Length < 2L * width * height) throw new ArgumentException("rgba16f too short.", nameof(rgba16f));
        if (blocks.Length < BcnDecoderGpu.BlocksSize(format, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
        (_bc6h ??= new Bc6hEncoderGpu(_accelerator)).Encode(rgba16f, width, height, format == BcnFormat.Bc6hSigned, blocks);
    }

    /// <summary>Encode a picture of RGBA16F pixels (8 bytes each) held by the host to BC6H; returns the blocks. An array of <c>Half</c> goes in through <c>MemoryMarshal.AsBytes</c>.</summary>
    public async Task<byte[]> EncodeHalfAsync(ReadOnlyMemory<byte> rgba16f, int width, int height, BcnFormat format)
    {
        ValidateHalf(format, width, height);
        long words = 2L * width * height;
        if (rgba16f.Length < 4 * words) throw new ArgumentException("rgba16f too short.", nameof(rgba16f));
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        await WarmUpAsync(format);
        var input = _stageHalf.Ensure(words);
        _stageOut.Ensure(size);
        // Copied, not cast: the memory need not begin at a multiple of 4.
        var copy = new uint[words];
        rgba16f.Span.Slice(0, (int)(4 * words)).CopyTo(System.Runtime.InteropServices.MemoryMarshal.AsBytes(copy.AsSpan()));
        input.SubView(0, words).CopyFromCPU(copy);
        EncodeHalf(input, width, height, format, _stageOut.View);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, size);
    }

    /// <summary>Encode a picture of RGBA16F pixels held in a browser TypedArray (of any kind, 8 bytes a pixel) to BC6H; returns the blocks as a Uint8Array.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeHalfAsync(TypedArray rgba16f, int width, int height, BcnFormat format)
    {
        ValidateHalf(format, width, height);
        if (rgba16f.ByteLength < 8L * width * height) throw new ArgumentException("rgba16f too short.", nameof(rgba16f));
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        await WarmUpAsync(format);
        var input = _stageHalf.Ensure((rgba16f.ByteLength + 3) / 4);
        _stageOut.Ensure(size);
        DeviceTransfer.Upload<uint>(input, rgba16f);
        EncodeHalf(input, width, height, format, _stageOut.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size);
    }

    private static void ValidateHalf(BcnFormat format, int width, int height)
    {
        if (!IsHalf(format)) throw new ArgumentOutOfRangeException(nameof(format), "BC6H only: the other formats take RGBA8 (Encode).");
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if ((long)width * height > int.MaxValue / 8) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
    }

    private void Launch(ArrayView<byte> rgba, ArrayView<byte> blocks, int width, int height, BcnFormat format, long size)
    {
        if (format == BcnFormat.Bc7) Bc7.Encode(rgba, width, height, Bc7Default, blocks);
        else (_encode ??= KernelLoadBatch.Run(_accelerator, () => _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int>(EncodeKernel)))((int)(size / 4), rgba, blocks, _tables.View, (int)format, width, height);
    }

    private static void Validate(BcnFormat format, int width, int height)
    {
        if (IsHalf(format)) throw new ArgumentOutOfRangeException(nameof(format), "BC6H takes 16-bit floats: EncodeHalf.");
        if (!Enum.IsDefined(format)) throw new ArgumentOutOfRangeException(nameof(format));
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if ((long)width * height > int.MaxValue / 4) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
    }

    // ------------------------------------------------------------------
    // Kernel
    // ------------------------------------------------------------------

    private static void EncodeKernel(Index1D word, ArrayView<byte> rgba, ArrayView<byte> blocks, ArrayView<int> t, int format, int width, int height)
    {
        bool bc1 = (format == (int)BcnFormat.Bc1) | (format == (int)BcnFormat.Bc1Alpha);
        bool signed = (format == (int)BcnFormat.Bc4Signed) | (format == (int)BcnFormat.Bc5Signed);
        bool bc5 = (format == (int)BcnFormat.Bc5) | (format == (int)BcnFormat.Bc5Signed);
        bool alphaFirst = (format == (int)BcnFormat.Bc2) | (format == (int)BcnFormat.Bc3);
        int wordsPerBlock = bc1 | (format == (int)BcnFormat.Bc4) | (format == (int)BcnFormat.Bc4Signed) ? 2 : 4;
        int block = word / wordsPerBlock;
        int wi = word - block * wordsPerBlock;
        int bw = (width + 3) >> 2;
        int x0 = (block % bw) * 4, y0 = (block / bw) * 4;
        // one call site per helper (a shader compiler inlines each call: five sites made the WebGL program too large for
        // ANGLE's D3D11 compiler on an RTX 2060 PC, an empty link error after ~144 s): pick the word's arguments first.
        // BC1: colour word wi. BC2, BC3: alpha (channel 3) words 0..1, colour words 2..3. BC4: red words 0..1. BC5: red 0..1, green 2..3.
        bool colour = bc1 | (alphaFirst & (wi >= 2));
        int channel = alphaFirst ? 3 : bc5 & (wi >= 2) ? 1 : 0;
        uint v;
        if (colour) v = ColourWord(rgba, t, x0, y0, width, height, wi & 1, format == (int)BcnFormat.Bc1Alpha);
        else if (format == (int)BcnFormat.Bc2) v = AlphaWord(rgba, x0, y0, width, height, wi);
        else v = ChannelWord(rgba, t, x0, y0, width, height, channel, wi & 1, signed);
        int o = word * 4;
        blocks[o] = (byte)v;
        blocks[o + 1] = (byte)(v >> 8);
        blocks[o + 2] = (byte)(v >> 16);
        blocks[o + 3] = (byte)(v >> 24);
    }

    /// <summary>Byte <paramref name="c"/> of block pixel <paramref name="p"/> (row-major 4x4), the nearest edge pixel outside.</summary>
    private static int Px(ArrayView<byte> rgba, int x0, int y0, int width, int height, int p, int c)
    {
        int x = x0 + (p & 3), y = y0 + (p >> 2);
        if (x >= width) x = width - 1;
        if (y >= height) y = height - 1;
        return rgba[(y * width + x) * 4 + c];
    }

    private static int To565(int r, int g, int b) => ((r & 0xF8) << 8) | ((g & 0xFC) << 3) | (b >> 3);

    /// <summary>
    /// Word <paramref name="wi"/> (0: c0 | c1 &lt;&lt; 16, 1: the indices) of the block's colour half. With
    /// <paramref name="transparency"/> (BC1 alone) pixels of an alpha below 128 are transparent.
    /// </summary>
    private static uint ColourWord(ArrayView<byte> rgba, ArrayView<int> t, int x0, int y0, int width, int height, int wi, bool transparency)
    {
        int r0 = 0, g0 = 0, b0 = 0, minR = 255, minG = 255, minB = 255, maxR = 0, maxG = 0, maxB = 0, clear = 0;
        bool solid = true, any = false;
        for (int p = 0; p < 16; p++)
        {
            if (transparency & (Px(rgba, x0, y0, width, height, p, 3) < 128)) clear |= 1 << p;
            else
            {
                int r = Px(rgba, x0, y0, width, height, p, 0), g = Px(rgba, x0, y0, width, height, p, 1), b = Px(rgba, x0, y0, width, height, p, 2);
                if (!any)
                {
                    r0 = r;
                    g0 = g;
                    b0 = b;
                    any = true;
                }
                solid &= ((r & 0xF8) == (r0 & 0xF8)) & ((g & 0xFC) == (g0 & 0xFC)) & ((b & 0xF8) == (b0 & 0xF8));
                minR = r < minR ? r : minR; maxR = r > maxR ? r : maxR;
                minG = g < minG ? g : minG; maxG = g > maxG ? g : maxG;
                minB = b < minB ? b : minB; maxB = b > maxB ? b : maxB;
            }
        }
        if (!any) return wi == 0 ? 0u : 0xFFFFFFFFu;
        int dr = maxR - minR, dg = maxG - minG, db = maxB - minB;
        int high = solid ? To565(r0, g0, b0) : To565(maxR - (dr >> 4), maxG - (dg >> 4), maxB - (db >> 4));
        int low = solid ? high : To565(minR + (dr >> 4), minG + (dg >> 4), minB + (db >> 4));
        if (wi == 0)
        {
            if (clear != 0) return (uint)low | ((uint)high << 16);
            return solid ? (uint)high << 16 : (uint)high | ((uint)low << 16);
        }
        if (solid & (clear == 0)) return 0x55555555u;
        int sum = dr + dg + db, range = t[DivBase + sum];
        uint idx = 0;
        for (int p = 0; p < 16; p++)
        {
            int s = Px(rgba, x0, y0, width, height, p, 0) - minR + Px(rgba, x0, y0, width, height, p, 1) - minG
                + Px(rgba, x0, y0, width, height, p, 2) - minB;
            int i;
            if (clear != 0)
            {
                // Position 0 (min, c0), 1 (half way, index 2) or 2 (max, c1).
                int q = solid ? 0 : (4 * s + sum) / (2 * sum);
                i = ((clear >> p) & 1) != 0 ? 3 : q == 0 ? 0 : q == 1 ? 2 : 1;
            }
            else
            {
                int q = (s * range) >> 16;
                // Position 0 (nearest min) .. 3 (nearest max) to index: min is c1 (1), max is c0 (0).
                i = q == 0 ? 1 : (q == 1 ? 3 : (q == 2 ? 2 : 0));
            }
            idx |= (uint)i << (2 * p);
        }
        return idx;
    }

    /// <summary>Word <paramref name="wi"/> of BC2's alphas: 8 of 4 bits, rounded to the nearest.</summary>
    private static uint AlphaWord(ArrayView<byte> rgba, int x0, int y0, int width, int height, int wi)
    {
        uint v = 0;
        for (int p = 0; p < 8; p++) v |= (uint)((Px(rgba, x0, y0, width, height, wi * 8 + p, 3) * 15 + 127) / 255) << (4 * p);
        return v;
    }

    /// <summary>Byte <paramref name="c"/> of a pixel, or its distance from -127 if the bytes are signed (-128 counts as -127).</summary>
    private static int Level(ArrayView<byte> rgba, int x0, int y0, int width, int height, int p, int c, bool signed)
    {
        int v = Px(rgba, x0, y0, width, height, p, c);
        if (!signed) return v;
        v = (sbyte)v + 127;
        return v < 0 ? 0 : v;
    }

    /// <summary>Word <paramref name="wi"/> of the one-channel block of channel <paramref name="c"/> (0 red, 1 green, 3 alpha).</summary>
    private static uint ChannelWord(ArrayView<byte> rgba, ArrayView<int> t, int x0, int y0, int width, int height, int c, int wi, bool signed)
    {
        int v0 = Level(rgba, x0, y0, width, height, 0, c, signed), zero = signed ? 127 : 0;
        int min = v0, max = v0;
        bool solid = true;
        for (int p = 1; p < 16; p++)
        {
            int v = Level(rgba, x0, y0, width, height, p, c, signed);
            solid &= v == v0;
            min = v < min ? v : min;
            max = v > max ? v : max;
        }
        if (solid) return wi == 0 ? (uint)((v0 - zero) & 0xFF) : 0u;
        int range = (8 << 13) / (1 + max - min);
        // 16 3-bit indices from bit 16 of the 64-bit block: pixels 0-4 and the low bit of 5 in word 0, the rest in word 1.
        ulong data = 0;
        for (int p = 0; p < 16; p++)
        {
            int q = ((Level(rgba, x0, y0, width, height, p, c, signed) - min) * range) >> 13;
            int i = q == 0 ? 1 : (q == 7 ? 0 : 8 - q);
            data |= (ulong)i << (3 * p);
        }
        return wi == 0 ? (uint)((max - zero) & 0xFF) | ((uint)((min - zero) & 0xFF) << 8) | ((uint)data << 16) : (uint)(data >> 16);
    }

    /// <summary>Release the table and staging buffers.</summary>
    public void Dispose()
    {
        _tables.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _bc7?.Dispose();
        _bc7AllModes?.Dispose();
        _bc6h?.Dispose();
        _rgbcx?.Dispose();
        _stageHalf.Dispose();
    }
}

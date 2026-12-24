// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AVIF encoder (AV1 Image File Format): RGBA with 8 bits a channel to a still picture or an animation. The pixels become full range YUV 4:2:0 with BT.601's matrix, as
// libavif makes them, or luma alone when the picture is grey; alpha, when a pixel has any transparency, is a second picture of luma alone. The AV1 encoder that also
// writes this library's AV1 videos codes them. An animation codes its frames against each other.
//
// The pictures stay on the accelerator from the pixels to the finished file; the boxes around them (AvifWriter) are made on the host from their lengths.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>AVIF encoder running on an ILGPU accelerator: still pictures and animations, with transparency.</summary>
/// <remarks>Not thread-safe: one in-flight encode per instance.</remarks>
public sealed class AvifEncoderGpu : IDisposable
{
    /// <summary>The matrix between RGB and YUV in H.273's count: BT.601.</summary>
    internal const int Matrix = 6;
    /// <summary>A temporal unit begins with its delimiter (an OBU without contents), which this file format leaves out.</summary>
    private const int DelimiterBytes = 2;
    /// <summary>A frame of an animation of which more than so many percent is new is coded without the others.</summary>
    private const int MostIntraPercent = 50;

    private readonly Accelerator _accelerator;
    private readonly AvifEncodeKernels _kernels;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<byte> _stageIn, _stageOut, _planes, _unit, _head;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _found;
    private Av1InterFrameEncoderGpu? _colour, _alpha;
    // the coded pictures of the file, one after the other
    private MemoryBuffer1D<byte, Stride1D.Dense>? _coded;
    private int _codedLength;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public AvifEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new AvifEncodeKernels(accelerator);
        _pacer = new LaunchPacer(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _planes = new StageBuffer<byte>(accelerator);
        _unit = new StageBuffer<byte>(accelerator);
        _head = new StageBuffer<byte>(accelerator);
        _found = accelerator.Allocate1D<int>(1);
    }

    /// <summary>
    /// Compile and load every kernel still pictures use, with <paramref name="animations"/> those of animations too, so the first encode does not wait for them (in a
    /// browser they take tens of seconds the first time).
    /// </summary>
    public async Task WarmUpAsync(bool animations = false)
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        await _kernels.EnsureKernelsAsync();
        await Coder(ref _colour, animations, default).WarmUpAsync();
    }

    private Av1InterFrameEncoderGpu Coder(ref Av1InterFrameEncoderGpu? coder, bool animated, Av1StreamFormat format)
    {
        coder ??= VideoFileEncoderGpu.NewAv1Encoder(_accelerator);
        coder.KeyFramesOnly = !animated;
        coder.Format = format;
        return coder;
    }

    // ------------------------------------------------------------------
    // Options
    // ------------------------------------------------------------------

    /// <summary>
    /// A size no file of <paramref name="pictureCount"/> pictures exceeds. Files are far smaller: an output view may be, too, as long as its file fits.
    /// </summary>
    public static long GetMaxEncodedSize(int width, int height, int pictureCount = 1, AvifEncodeOptions? options = null)
    {
        if (pictureCount <= 0) throw new ArgumentOutOfRangeException(nameof(pictureCount));
        return AvifWriter.MaxHead(pictureCount, options ?? new()) + 2L * pictureCount * Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height);
    }

    /// <summary>The AV1 quantizer index of a quality: libavif's quantizer (0 to 63) in AV1 encoders' table, at least 1, because 0 would be lossless.</summary>
    internal static int QIndex(int quality) => VideoFileEncodeOptions.QIndexFromCrf(((100 - quality) * 63 + 50) / 100);

    private static void Check(long available, int width, int height, int count, bool animated, AvifEncodeOptions o)
    {
        if (width <= 0 || width > 65535) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0 || height > 65535) throw new ArgumentOutOfRangeException(nameof(height));
        if (count <= 0) throw new ArgumentOutOfRangeException("pictureCount", "At least one frame.");
        long need = (long)width * height * 4 * count;
        if (available < need) throw new ArgumentException($"rgba must hold {need} bytes for {count} picture(s) of {width}x{height}.", animated ? "rgbaFrames" : "rgba");
        if (o.Quality is < 0 or > 100 || o.AlphaQuality is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(o), "Quality and AlphaQuality must be 0..100.");
        if (o.Orientation is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(o), "Orientation must be 1..8.");
        if (o.ColorPrimaries is < 0 or > 255 || o.TransferCharacteristics is < 0 or > 255) throw new ArgumentOutOfRangeException(nameof(o), "ColorPrimaries and TransferCharacteristics must be 0..255.");
        if (!animated) return;
        if (o.LoopCount < 0) throw new ArgumentOutOfRangeException(nameof(o), "LoopCount must not be negative.");
        if (o.FrameDelaysMs is null && o.FrameDelayMs is < 1 or > 655350) throw new ArgumentOutOfRangeException(nameof(o), "FrameDelayMs must be 1..655350.");
        if (o.FrameDelaysMs is not { } delays) return;
        if (delays.Count != count) throw new ArgumentException($"FrameDelaysMs has {delays.Count} entries for {count} frame(s).", nameof(o));
        foreach (int d in delays) if (d is < 1 or > 655350) throw new ArgumentOutOfRangeException(nameof(o), "Frame delays must be 1..655350 ms.");
    }

    /// <summary>A profile for RGB pixels: a file of luma alone cannot have one.</summary>
    private static bool IsRgbProfile(byte[]? icc) => icc is { Length: >= 20 } && icc.AsSpan(16, 4).SequenceEqual("RGB "u8);

    // ------------------------------------------------------------------
    // Encoding
    // ------------------------------------------------------------------

    /// <summary>Codes the pictures into <see cref="_coded"/>; returns the file's bytes in front of them.</summary>
    private async Task<byte[]> CodeAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, bool animated, AvifEncodeOptions o)
    {
        await _kernels.EnsureKernelsAsync();
        var arg = AvifEncodeKernels.Arguments(width, height, out long length);
        var planes = _planes.Ensure(length);
        void Convert(int k)
        {
            var (view, first) = PngEncoderGpu.PicturesFrom(pictures, k, 1, (long)width * height * 4, 4);
            arg.First = first;
            _kernels.Planes(view, planes, _found.View, arg);
        }
        // whether there is colour and transparency at all counts for all frames
        _found.View.MemSetToZero();
        for (int k = 0; k < count; k++)
        {
            Convert(k);
            await _pacer.LaunchedAsync();
        }
        int found = (await _found.View.CopyToHostAsync())[0];
        bool grey = (found & AvifEncodeKernels.Coloured) == 0 && !IsRgbProfile(o.IccProfile), transparent = (found & AvifEncodeKernels.Transparent) != 0;

        int[]? delays = !animated ? null : o.FrameDelaysMs?.ToArray() ?? Enumerable.Repeat(o.FrameDelayMs, count).ToArray();
        // (the level a decoder must have depends on the pictures a second)
        int rate = delays == null ? 1 : 1000, per = delays?.Min() ?? 1;
        var tiles = Av1Level.TileLayout(width, height, VideoFileEncoderGpu.Av1TileSuperblocks, Av1TileLayout.HardwareDecoderMaxTiles, rate, per, Av1Level.MaximumParameters);
        int pixels = width * height, chroma = ((width + 1) >> 1) * ((height + 1) >> 1);
        ArrayView1D<byte, Stride1D.Dense> y = planes.SubView(0, pixels), u = planes.SubView(arg.UAt, chroma), v = planes.SubView(arg.VAt, chroma), a = planes.SubView(arg.AlphaAt, pixels);
        var colourCoder = Coder(ref _colour, animated, new Av1StreamFormat(grey, StillPicture: !animated, FullRange: true, (o.ColorPrimaries, o.TransferCharacteristics, Matrix)));
        var alphaCoder = transparent ? Coder(ref _alpha, animated, new Av1StreamFormat(Monochrome: true, StillPicture: !animated, FullRange: true)) : null;
        int quantizer = QIndex(o.Quality), alphaQuantizer = QIndex(o.AlphaQuality ?? o.Quality);

        _codedLength = 0;
        AvifStream? colours = null, alphas = null;
        for (int k = 0; k < count; k++)
        {
            if (count > 1) Convert(k);
            colours = await AddAsync(colours, colourCoder, y, u, v, grey, quantizer);
            if (alphaCoder != null) alphas = await AddAsync(alphas, alphaCoder, a, a, a, true, alphaQuantizer);
        }
        byte[] head = AvifWriter.Head(width, height, colours!, alphas, _codedLength, o.Orientation ?? AvifWriter.OrientationOf(o.Exif), delays, o);
        if ((long)head.Length + _codedLength > int.MaxValue) throw new InvalidOperationException("The file would exceed 2 GB.");
        return head;

        // codes a picture and adds it to its stream
        async Task<AvifStream> AddAsync(AvifStream? stream, Av1InterFrameEncoderGpu coder, ArrayView1D<byte, Stride1D.Dense> first, ArrayView1D<byte, Stride1D.Dense> second,
            ArrayView1D<byte, Stride1D.Dense> third, bool monochrome, int q)
        {
            var unit = _unit.Ensure(Av1KeyframeEncoderGpu.GetMaxEncodedSize(width, height));
            int n = stream == null ? 0 : await coder.EncodeFrameAsync(first, second, third, width, height, q, tiles, unit, MostIntraPercent);
            // the first one, or a new scene: more than the last frame that stands alone needed is no gain
            bool key = n == 0 || n - DelimiterBytes > stream!.Samples.FindLast(s => s.Key).Length;
            if (key) n = await coder.EncodeKeyFrameAsync(first, second, third, width, height, q, tiles, unit, rate, per);
            stream ??= new AvifStream(await ConfigurationAsync(unit, n), monochrome, new());
            stream.Samples.Add(new AvifSample(_codedLength, n - DelimiterBytes, key));
            await KeepAsync(unit, DelimiterBytes, n - DelimiterBytes);
            return stream;
        }
    }

    /// <summary>The av1C box's contents for the stream that begins with the key frame in <paramref name="unit"/>.</summary>
    private static async Task<byte[]> ConfigurationAsync(ArrayView1D<byte, Stride1D.Dense> unit, int length)
    {
        byte[] start = await unit.SubView(0, Math.Min(length, 64)).CopyToHostAsync();
        if (start[0] != 0x12 || start[1] != 0 || !Av1Isobmff.SplitHead(start, length, out _, out byte[] sequenceHeader) || sequenceHeader.Length == 0)
            throw new InvalidOperationException("The AV1 encoder's key frame does not begin with a temporal delimiter and a sequence header.");
        return Av1Isobmff.BuildAv1C(sequenceHeader);
    }

    /// <summary>Puts bytes behind the coded pictures there are.</summary>
    private async Task KeepAsync(ArrayView1D<byte, Stride1D.Dense> unit, int from, int length)
    {
        long need = (long)_codedLength + length;
        if (need > int.MaxValue) throw new InvalidOperationException("The file would exceed 2 GB.");
        if (_coded == null || _coded.Length < need)
        {
            var larger = _accelerator.Allocate1D<byte>(Math.Max(need, _codedLength == 0 ? need : 2L * _coded!.Length));
            if (_codedLength > 0) _kernels.Copy(_coded!.View, larger.View, 0, 0, _codedLength);
            await _accelerator.SynchronizeAsync();
            _coded?.Dispose();
            _coded = larger;
        }
        _kernels.Copy(unit, _coded.View, from, _codedLength, length);
        _codedLength += length;
    }

    /// <summary>Writes <paramref name="head"/> and the coded pictures to <paramref name="output"/>; returns the file's length.</summary>
    private async Task<int> AssembleAsync(byte[] head, ArrayView1D<byte, Stride1D.Dense> output)
    {
        int length = head.Length + _codedLength;
        if (output.Length < length) throw new ArgumentException($"output must hold {length} bytes.", nameof(output));
        var start = _head.Ensure(head.Length);
        DeviceTransfer.Upload(start, head);
        _kernels.Copy(start, output, 0, 0, head.Length);
        _kernels.Copy(_coded!.View, output, 0, head.Length, _codedLength);
        await _accelerator.SynchronizeAsync();
        return length;
    }

    /// <summary>
    /// Encode tightly packed RGBA8 (straight alpha) that is on the accelerator; the file is written to <paramref name="output"/>. Returns its length. Throws
    /// <see cref="ArgumentException"/> naming the needed size when <paramref name="output"/> is too small (<see cref="GetMaxEncodedSize"/> never is).
    /// </summary>
    public async Task<int> EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, ArrayView1D<byte, Stride1D.Dense> output, AvifEncodeOptions? options = null)
    {
        options ??= new();
        Check(rgba.Length, width, height, 1, false, options);
        return await AssembleAsync(await CodeAsync(rgba, width, height, 1, false, options), output);
    }

    /// <summary>
    /// Encode <paramref name="pictureCount"/> pictures of the same size, stored back to back on the accelerator, as an animated AVIF file (an image sequence) written to
    /// <paramref name="output"/>. Returns the file's length. Throws <see cref="ArgumentException"/> naming the needed size when <paramref name="output"/> is too small.
    /// </summary>
    public async Task<int> EncodeAnimationAsync(ArrayView1D<byte, Stride1D.Dense> rgbaFrames, int width, int height, int pictureCount, ArrayView1D<byte, Stride1D.Dense> output,
        AvifEncodeOptions? options = null)
    {
        options ??= new();
        Check(rgbaFrames.Length, width, height, pictureCount, true, options);
        return await AssembleAsync(await CodeAsync(rgbaFrames, width, height, pictureCount, true, options), output);
    }

    /// <summary>The whole file from pictures in <see cref="_stageIn"/> in <see cref="_stageOut"/>; returns its length.</summary>
    private async Task<int> EncodeStagedAsync(int width, int height, int count, bool animated, AvifEncodeOptions options)
    {
        byte[] head = await CodeAsync(_stageIn.View, width, height, count, animated, options);
        return await AssembleAsync(head, _stageOut.Ensure(head.Length + _codedLength));
    }

    private async Task<byte[]> EncodeHostAsync(ReadOnlyMemory<byte> rgba, int width, int height, int count, bool animated, AvifEncodeOptions? options)
    {
        options ??= new();
        Check(rgba.Length, width, height, count, animated, options);
        _stageIn.Ensure(rgba.Length);
        DeviceTransfer.Upload(_stageIn.View, rgba.Span);
        int length = await EncodeStagedAsync(width, height, count, animated, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>Encode managed RGBA8 (straight alpha); returns the file (a terminal CPU sink; in a browser prefer the TypedArray overload).</summary>
    public Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, AvifEncodeOptions? options = null)
        => EncodeHostAsync(rgba, width, height, 1, false, options);

    /// <summary>Encode managed RGBA8 pictures (back to back) as an animated AVIF file.</summary>
    public Task<byte[]> EncodeAnimationAsync(ReadOnlyMemory<byte> rgbaFrames, int width, int height, int pictureCount, AvifEncodeOptions? options = null)
        => EncodeHostAsync(rgbaFrames, width, height, pictureCount, true, options);

    [SupportedOSPlatform("browser")]
    private async Task<Uint8Array> EncodeTypedAsync(TypedArray rgba, int width, int height, int count, bool animated, AvifEncodeOptions? options)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        options ??= new();
        Check(rgba.ByteLength, width, height, count, animated, options);
        _stageIn.Ensure(rgba.ByteLength);
        DeviceTransfer.Upload(_stageIn.View, rgba);
        int length = await EncodeStagedAsync(width, height, count, animated, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
    }

    /// <summary>Encode RGBA8 held in a JS typed array (browser accelerators only); the file comes back as a JS <see cref="Uint8Array"/>, which the caller disposes.</summary>
    [SupportedOSPlatform("browser")]
    public Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, AvifEncodeOptions? options = null)
        => EncodeTypedAsync(rgba, width, height, 1, false, options);

    /// <summary>
    /// Encode RGBA8 pictures (back to back) held in a JS typed array as an animated AVIF file (browser accelerators only); returns the file as a JS <see cref="Uint8Array"/>,
    /// which the caller disposes.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public Task<Uint8Array> EncodeAnimationAsync(TypedArray rgbaFrames, int width, int height, int pictureCount, AvifEncodeOptions? options = null)
        => EncodeTypedAsync(rgbaFrames, width, height, pictureCount, true, options);

    /// <summary>Release the AV1 encoders and buffers.</summary>
    public void Dispose()
    {
        _colour?.Dispose();
        _alpha?.Dispose();
        _coded?.Dispose();
        _found.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
        _planes.Dispose();
        _unit.Dispose();
        _head.Dispose();
    }
}

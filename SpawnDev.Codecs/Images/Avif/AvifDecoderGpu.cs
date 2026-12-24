// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AVIF decoder: stills, grids and image sequences, every AV1 profile (4:0:0, 4:2:0, 4:2:2, 4:4:4; 8, 10 and 12 bits), alpha as its own AV1 picture. The host reads
// the container (AvifFile) and the AV1 headers; the entropy decode, reconstruction, filters, film grain (Av1DecoderGpu), the grid's composition, the colour
// conversion and the transformations are kernels. Pixels come to the host only when the caller asks for managed output.
//
// The three overloads of every image codec here: ArrayView1D, ReadOnlyMemory<byte>, TypedArray. As for AV1 packets, the compressed file itself is read by the host in
// each of them (headers are found on the way through it); it is the small part.
//
// Colours: the matrix, range and primaries of the container's colr box, else the AV1 sequence header's. Values are the exact conversion's, rounded to the nearest
// one (AvifPixelKernels); libavif's fast path (libyuv) is up to 3 of 255 away from that. ICC profiles and transfer curves are not applied: HDR pictures stay PQ or HLG.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Avif;

/// <summary>AVIF decoder running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance. Keep an instance: it holds the kernels it built.</remarks>
public sealed class AvifDecoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly AvifPixelKernels _kernels;
    private Av1DecoderGpu? _colour, _alpha;
    private readonly StageBuffer<byte> _stageOut, _rgba, _gridColour, _gridAlpha, _noAlpha, _deep, _map;
    private readonly AvifToneMapper _tone;
    private readonly AvifCurvedKernel _curved;
    private readonly AvifTransformKernels _transform;
    private readonly List<StageBuffer<byte>> _inputs = new();
    private readonly StageBuffer<byte> _computed, _computedAlpha;

    /// <summary>How large a picture may be. Files above it are refused with a <see cref="DecodeLimitException"/> before memory is taken for them; the facts about them stay readable.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>A decoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public AvifDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new AvifPixelKernels(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _rgba = new StageBuffer<byte>(accelerator);
        _gridColour = new StageBuffer<byte>(accelerator);
        _gridAlpha = new StageBuffer<byte>(accelerator);
        _noAlpha = new StageBuffer<byte>(accelerator);
        _deep = new StageBuffer<byte>(accelerator);
        _map = new StageBuffer<byte>(accelerator);
        _tone = new AvifToneMapper(accelerator);
        _curved = new AvifCurvedKernel(accelerator);
        _transform = new AvifTransformKernels(accelerator);
        _computed = new StageBuffer<byte>(accelerator);
        _computedAlpha = new StageBuffer<byte>(accelerator);
    }

    /// <summary>
    /// Compile and load the kernels common files use, so the first decode does not wait for them (in a browser the AV1 decoder's take tens of seconds the first time).
    /// With <paramref name="everyTool"/> also the AV1 parser for rare tools (palettes among them, which files made of drawings and screenshots use), what applies gain maps, and what constant luminance, ICtCp and 16 bits need.
    /// </summary>
    public async Task WarmUpAsync(bool everyTool = false)
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        await _kernels.EnsureKernelsAsync();
        if (everyTool)
        {
            await _tone.EnsureKernelsAsync();
            await _curved.EnsureKernelsAsync();
            await _transform.EnsureKernelsAsync();
        }
        await (_colour ??= new Av1DecoderGpu(_accelerator)).WarmUpAsync(everyTool);
    }

    // ------------------------------------------------------------------
    // Facts
    // ------------------------------------------------------------------

    private static ImageInfo InfoOf(AvifFile file, AvifDecodeOptions? options)
    {
        var (width, height) = file.Size;
        int orientation = file.Orientation;
        if (options?.ApplyTransforms == true)
        {
            var (_, _, w, h) = file.CleanAperture ?? (0, 0, width, height);
            (width, height) = AvifPixelKernels.Turned(w, h, orientation);
            orientation = 1;
        }
        byte flags = file.Configuration[2];   // av1C: tier, high_bitdepth, twelve_bit, monochrome, subsampling x, y, sample position
        int depth = (flags & 0x40) == 0 ? 8 : (flags & 0x20) != 0 ? 12 : 10;
        bool alpha = file.AlphaTrack != null;
        if (!file.Animated)
        {
            var shown = file.Shown(options?.PrimaryItemOnly == true);
            alpha = shown.Alpha != null;
            if (shown.Item.Type == "sato") depth = file.TransformOf(shown.Item).Depth;
        }
        return new ImageInfo(ImageFormat.Avif, width, height, alpha, depth, file.Animated ? file.ColorTrack!.Samples.Count : 1, orientation);
    }

    private static AvifFileInfo FactsOf(AvifFile file, AvifDecodeOptions? options)
    {
        byte flags = file.Configuration[2];
        var nclx = file.Nclx ?? new AvifNclx(2, 2, 2, false);
        var shown = file.Animated ? (Item: null!, Alpha: null, file.Premultiplied) : file.Shown(options?.PrimaryItemOnly == true);
        var (columns, rows) = file.Animated ? (1, 1) : file.Grid(shown.Item);
        options?.Validate();
        double? applied = null;
        if (options?.DisplayHeadroom is { } display && file.HasGainMap)
        {
            var goal = GoalOf(file, file.ToneMap, display, (nclx.Primaries, nclx.Transfer), options);
            applied = goal.Headroom;
            nclx = nclx with { Primaries = goal.Primaries, Transfer = goal.Transfer };
        }
        else if (options?.DisplayHeadroom != null) nclx = nclx with { Primaries = options.OutputPrimaries ?? nclx.Primaries, Transfer = options.OutputTransfer ?? nclx.Transfer };
        return new AvifFileInfo(InfoOf(file, options), ChromaSamplingExtensions.From(flags >> 3 & 1, flags >> 2 & 1), (flags & 0x10) != 0, shown.Premultiplied,
            nclx.Primaries, nclx.Transfer, nclx.Matrix, nclx.FullRange, file.Animated, columns, rows, file.CleanAperture, file.HasGainMap, applied, shown.Item?.Type == "sato",
            file.LayerEnds(options?.PrimaryItemOnly == true));
    }

    private static AvifToneGoal GoalOf(AvifFile file, in AvifToneMap tone, double display, (int Primaries, int Transfer) ofBase, AvifDecodeOptions options)
    {
        var alternate = AvifFile.NclxOf(file.ToneMapped!.Properties.Where(p => p.Type == "colr").Select(p => p.Data)) ?? new AvifNclx(2, 2, 2, false);
        return AvifToneMapper.Goal(tone, display, ofBase, (alternate.Primaries, alternate.Transfer), options.OutputPrimaries, options.OutputTransfer);
    }

    private static AvifGainMapInfo? GainMapOf(AvifFile file)
    {
        if (!file.HasGainMap) return null;
        var tone = file.ToneMap;
        var (columns, rows, _) = file.Cells(file.GainMap!);
        var (width, height) = file.GainMap!.Size;
        byte flags = file.ConfigurationOf(file.GainMap)[2];
        var colours = file.ToneMapped!.Properties.Where(p => p.Type == "colr").Select(p => p.Data).ToList();
        var alternate = AvifFile.NclxOf(colours) ?? new AvifNclx(2, 2, 2, false);
        static (double, double, double) Three(double[] v) => (v[0], v[1], v[2]);
        return new AvifGainMapInfo(width, height, (flags & 0x40) == 0 ? 8 : (flags & 0x20) != 0 ? 12 : 10, ChromaSamplingExtensions.From(flags >> 3 & 1, flags >> 2 & 1), (flags & 0x10) != 0, columns, rows,
            tone.BaseHeadroom, tone.AlternateHeadroom, Three(tone.Minimum), Three(tone.Maximum), Three(tone.Gamma), Three(tone.BaseOffset), Three(tone.AlternateOffset), tone.UsesBasePrimaries,
            alternate.Primaries, alternate.Transfer, AvifFile.IccOf(colours));
    }

    private static AvifGainMapInfo NeededGainMapOf(AvifFile file) => GainMapOf(file) ?? throw new InvalidOperationException("The file has no gain map (AvifFileInfo.HasGainMap says so).");

    private static ImageInfo PictureOf(AvifGainMapInfo map) => new(ImageFormat.Avif, map.Width, map.Height, false, map.BitDepth, 1);

    private static AvifMetadata MetadataOf(AvifFile file) => new(file.IccProfile, file.Exif, file.Xmp);

    private static async Task<AvifFile> OpenAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        if (fileLength <= 0 || fileLength > file.Length) throw new ArgumentOutOfRangeException(nameof(fileLength));
        return AvifFile.Read(await DeviceTransfer.DownloadAsync(file, fileLength));
    }

    private static AvifFile Open(ReadOnlyMemory<byte> file)
        => file.IsEmpty ? throw new ArgumentException("File is empty.", nameof(file)) : AvifFile.Read(file.ToArray());

    [SupportedOSPlatform("browser")]
    private static AvifFile Open(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        return AvifFile.Read(file.ReadBytes());
    }

    // ------------------------------------------------------------------
    // Decode
    // ------------------------------------------------------------------

    /// <summary>Decode a packet; whatever is wrong with it becomes an <see cref="ImageDecodeException"/>. (Every picture and every sequence starts with a reset decoder.)</summary>
    private static async Task<(Av1PictureFormat Format, ArrayView1D<byte, Stride1D.Dense> Planes)?> DecodePacketAsync(Av1DecoderGpu decoder, ReadOnlyMemory<byte> packet)
    {
        try { return await decoder.DecodePacketOnDeviceAsync(packet); }
        catch (Exception e) when (e is InvalidDataException or IndexOutOfRangeException or ArgumentException or OverflowException)
        {
            throw new ImageDecodeException(ImageFormat.Avif, "damaged AV1 data: " + e.Message);
        }
    }

    /// <summary>The planes of an item: its AV1 picture's, or those of a grid put together. For alpha only the luma plane is. <paramref name="wanted"/>: the layer to show, null for the best.</summary>
    private async Task<(Av1PictureFormat Format, ArrayView<byte> Planes)> DecodeItemAsync(AvifFile file, AvifItem item, bool alpha, int? wanted)
    {
        if (item.Type == "sato") return await ComputeItemAsync(file, item, alpha, wanted);
        var decoder = alpha ? _alpha ??= new Av1DecoderGpu(_accelerator) : _colour ??= new Av1DecoderGpu(_accelerator);
        var (width, height) = item.Size;
        Limits.CheckPixels("AVIF item", width, height);
        var (columns, rows, cells) = file.Cells(item);
        Av1PictureFormat whole = default;
        ArrayView<byte> planes = default;
        for (int k = 0; k < cells.Count; k++)
        {
            var cell = cells[k];
            // a1op: the operating point; lsel: the one layer to show (0xFFFF: the best of the operating point)
            int point = cell.Property("a1op") is { Length: >= 1 } a1op ? a1op[0] : 0;
            int layer = cell.Property("lsel") is { Length: >= 2 } lsel ? lsel[0] << 8 | lsel[1] : 0xFFFF;
            Limits.CheckPixels("AVIF tile", cell.Size.Width, cell.Size.Height);
            decoder.Limits = Limits;
            decoder.Reset();
            if (layer == 0xFFFF) layer = wanted ?? 3;
            decoder.SelectLayers(point, Math.Min(layer, 3));
            var (format, picture) = await DecodePacketAsync(decoder, file.Data(cell, wanted)) ?? throw AvifFile.Damaged($"item {cell.Id} shows no picture");
            var size = cell.Size;
            if (format.Width != size.Width || format.Height != size.Height) throw AvifFile.Damaged($"item {cell.Id} is {format.Width}x{format.Height}, its header says {size.Width}x{size.Height}");
            if (item.Type != "grid") return (format, picture);

            if (k == 0)
            {
                whole = format with { Width = width, Height = height };
                if ((long)size.Width * columns < width || (long)size.Height * rows < height) throw AvifFile.Damaged("a grid larger than its cells");
                // (each may be decoded for nothing otherwise, and each may be as large as AV1 allows)
                if ((long)size.Width * (columns - 1) >= width || (long)size.Height * (rows - 1) >= height) throw AvifFile.Damaged("a grid with cells outside of its picture");
                if (whole.PlanarBytes > int.MaxValue) throw AvifFile.Damaged("a grid that is too large");
                planes = (alpha ? _gridAlpha : _gridColour).Ensure(whole.PlanarBytes);
            }
            else if (format with { Width = width, Height = height } != whole || size != cells[0].Size) throw AvifFile.Damaged($"item {cell.Id} is not like the first cell of its grid");
            int x = k % columns * format.Width, y = k / columns * format.Height, each = format.BytesPerSample;
            if ((x & format.SubsamplingX) != 0 || (y & format.SubsamplingY) != 0) throw AvifFile.Damaged("a grid whose cells have an odd size");
            _kernels.Copy(picture, 0, format.Width * each, planes, (y * width + x) * each, width * each, Math.Min(format.Width, width - x) * each, Math.Min(format.Height, height - y));
            if (!alpha)
            {
                int cx = x >> format.SubsamplingX, cy = y >> format.SubsamplingY, cw = whole.ChromaWidth, ch = whole.ChromaHeight;
                for (int plane = 0; plane < 2; plane++)
                    _kernels.Copy(picture, (format.Width * format.Height + plane * format.ChromaWidth * format.ChromaHeight) * each, format.ChromaWidth * each,
                        planes, (width * height + plane * cw * ch + cy * cw + cx) * each, cw * each, Math.Min(format.ChromaWidth, cw - cx) * each, Math.Min(format.ChromaHeight, ch - cy));
            }
        }
        await _accelerator.SynchronizeAsync();
        return (whole, planes);
    }

    /// <summary>The planes of a sato item: its inputs decoded one after the other, then its expression for each sample.</summary>
    private async Task<(Av1PictureFormat Format, ArrayView<byte> Planes)> ComputeItemAsync(AvifFile file, AvifItem item, bool alpha, int? wanted)
    {
        var transform = file.TransformOf(item);
        await _transform.EnsureKernelsAsync();
        Av1PictureFormat first = default;
        var inputs = new (ArrayView<byte> Planes, bool Wide)[transform.Inputs.Length];
        for (int k = 0; k < inputs.Length; k++)
        {
            if (k > 0 && !transform.Expression.Tokens.Any(t => t.Kind == k + 1)) continue;
            var (format, planes) = await DecodeItemAsync(file, transform.Inputs[k], alpha, wanted);
            if (k == 0) first = format;
            else if ((format.Width, format.Height) != (first.Width, first.Height) || !alpha && (format.Monochrome, format.SubsamplingX, format.SubsamplingY) != (first.Monochrome, first.SubsamplingX, first.SubsamplingY))
                throw AvifFile.Damaged($"input {transform.Inputs[k].Id} of a sample transform is not like the first one");
            // the next input is decoded where this one lies
            int bytes = checked((int)(alpha ? (long)format.Width * format.Height * format.BytesPerSample : format.PlanarBytes));
            while (_inputs.Count <= k) _inputs.Add(new StageBuffer<byte>(_accelerator));
            var kept = _inputs[k].Ensure(bytes);
            _kernels.Copy(planes, 0, bytes, kept, 0, bytes, bytes, 1);
            await _accelerator.SynchronizeAsync();
            inputs[k] = (kept, format.BytesPerSample == 2);
        }
        var result = first with { BitDepth = transform.Depth };
        if (result.PlanarBytes > int.MaxValue) throw new NotSupportedException($"AVIF: a computed picture of {result.Width}x{result.Height} with {result.BitDepth} bits is too large here.");
        int samples = alpha ? result.Width * result.Height : (int)(result.PlanarBytes / result.BytesPerSample);
        var output = (alpha ? _computedAlpha : _computed).Ensure((long)samples * result.BytesPerSample);
        _transform.Apply(transform.Expression, inputs, samples, output, transform.Depth);
        await _accelerator.SynchronizeAsync();
        return (result, output);
    }

    /// <summary>Load the kernel a picture's matrix or depth needs beyond the usual one.</summary>
    private Task EnsureMatrixAsync(AvifNclx? nclx, Av1PictureFormat picture)
        => AvifCurvedKernel.Takes(nclx?.Matrix ?? picture.MatrixCoefficients, picture) ? _curved.EnsureKernelsAsync() : Task.CompletedTask;

    /// <summary>Queue the conversion of planes to RGBA, by the container's colour description or else the stream's.</summary>
    private void ToRgba(AvifNclx? nclx, Av1PictureFormat picture, ArrayView<byte> planes, Av1PictureFormat? alphaFormat, ArrayView<byte> alpha, bool premultiplied, ArrayView<byte> output, PixelFormat format)
    {
        int matrix = nclx?.Matrix ?? picture.MatrixCoefficients, primaries = nclx?.Primaries ?? picture.ColorPrimaries;
        bool full = nclx?.FullRange ?? picture.FullRange;
        var arg = AvifPixelKernels.Arguments(picture, matrix, primaries, full, alphaFormat, premultiplied, format)
            ?? throw new NotSupportedException($"AVIF: the matrix {matrix} of H.273 with this chroma format and range has no conversion to RGB here.");
        if (AvifCurvedKernel.Takes(matrix, picture))
            _curved.Convert(planes, alpha, output, arg, picture, full, matrix, primaries, nclx?.Transfer ?? picture.TransferCharacteristics);
        else _kernels.Convert(planes, alpha, output, arg);
    }

    /// <summary>Queue everything between the planes and the caller's pixels.</summary>
    private void Convert(AvifFile file, (Av1PictureFormat Format, ArrayView<byte> Planes) colour, (Av1PictureFormat Format, ArrayView<byte> Planes)? alpha,
        bool premultiplied, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format, bool transform, AvifDecodeOptions? options, (int Width, int Height) map)
    {
        var picture = colour.Format;
        if (alpha is { } a && (a.Format.Width != picture.Width || a.Format.Height != picture.Height))
            throw AvifFile.Damaged($"alpha is {a.Format.Width}x{a.Format.Height}, the picture {picture.Width}x{picture.Height}");
        var nclx = file.Nclx;
        var ofBase = (Primaries: nclx?.Primaries ?? picture.ColorPrimaries, Transfer: nclx?.Transfer ?? picture.TransferCharacteristics);
        AvifToneMap tone = map.Width > 0 ? file.ToneMap : AvifToneMap.None;
        AvifToneGoal? goal = options?.DisplayHeadroom is not { } display ? null
            : map.Width > 0 ? GoalOf(file, tone, display, ofBase, options) : new AvifToneGoal(0, 0, options.OutputPrimaries ?? ofBase.Primaries, options.OutputTransfer ?? ofBase.Transfer);
        if (goal is { Weight: 0 } same && (same.Primaries, same.Transfer) == ofBase) goal = null;   // the base picture as it is
        if (goal != null && nclx == null && file.IccProfile != null) throw new NotSupportedException("AVIF: the colours are described by an ICC profile only, which is not applied here; a gain map needs them.");
        var none = _noAlpha.Ensure(4);
        ArrayView<byte> opaque = alpha?.Planes ?? none;
        int bytes = ImageInfo.BytesPerPixel(format);
        long pixels = (long)picture.Width * picture.Height;
        ArrayView<byte> rgba = transform ? _rgba.Ensure(pixels * bytes) : output;
        if (goal is not { } wanted) ToRgba(nclx, picture, colour.Planes, alpha?.Format, opaque, premultiplied, rgba, format);
        else
        {
            var deep = _deep.Ensure(pixels * 8);
            ToRgba(nclx, picture, colour.Planes, alpha?.Format, opaque, premultiplied, deep, PixelFormat.Rgba16);
            int alternate = map.Width > 0 ? AvifFile.NclxOf(file.ToneMapped!.Properties.Where(p => p.Type == "colr").Select(p => p.Data))?.Primaries ?? 2 : 2;
            _tone.Apply(deep, picture.Width, picture.Height, ofBase, _map.Ensure(8), Math.Max(map.Width, 1), Math.Max(map.Height, 1), tone, alternate, wanted, rgba, format);
        }
        if (!transform) return;
        var (x, y, w, h) = file.CleanAperture ?? (0, 0, picture.Width, picture.Height);
        _kernels.Place(rgba, picture.Width, x, y, w, h, file.Orientation, output, bytes);
    }

    /// <summary>Decode the gain map's picture to RGBA, as it is stored.</summary>
    private async Task<(int Width, int Height)> DecodeMapAsync(AvifFile file, Func<long, ArrayView<byte>> output, PixelFormat format)
    {
        var item = file.GainMap!;
        var (picture, planes) = await DecodeItemAsync(file, item, alpha: false, wanted: null);
        var nclx = AvifFile.NclxOf(file.ColoursOf(item));
        await EnsureMatrixAsync(nclx, picture);
        ToRgba(nclx, picture, planes, null, _noAlpha.Ensure(4), false, output((long)picture.Width * picture.Height * ImageInfo.BytesPerPixel(format)), format);
        await _accelerator.SynchronizeAsync();   // (the picture's own decode takes the planes' place)
        return (picture.Width, picture.Height);
    }

    private async Task<AvifGainMapInfo> DecodeMapIntoAsync(AvifFile file, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format)
    {
        var map = NeededGainMapOf(file);
        long bytes = PictureOf(map).GetPixelBufferSize(format);
        if (output.Length < bytes) throw new ArgumentException($"output must hold {bytes} bytes for a gain map of {map.Width}x{map.Height} {format}.", nameof(output));
        await _kernels.EnsureKernelsAsync();
        await DecodeMapAsync(file, _ => output, format);
        return map;
    }

    private async Task<AvifGainMapInfo> DecodeMapToStageAsync(AvifFile file, PixelFormat format)
    {
        _stageOut.Ensure(PictureOf(NeededGainMapOf(file)).GetPixelBufferSize(format));
        return await DecodeMapIntoAsync(file, _stageOut.View, format);
    }

    /// <summary>Decode the wanted frames; <paramref name="output"/> has one while <paramref name="onFrame"/> runs.</summary>
    /// <param name="given">The caller's output; without one the stage buffer, which is taken when the first picture has been decoded: AV1 has no least size for a frame, but damaged data show there.</param>
    private async Task<ImageInfo> DecodeFramesCoreAsync(AvifFile file, ArrayView1D<byte, Stride1D.Dense>? given, Func<ImageFrameInfo, Task>? onFrame, Func<int, bool>? want,
        PixelFormat format, AvifDecodeOptions? options, CancellationToken cancellationToken)
    {
        options?.Validate();
        var info = InfoOf(file, options);
        long bytes = info.GetPixelBufferSize(format);
        if (given is { } room && room.Length < bytes) throw new ArgumentException($"output must hold {bytes} bytes for {info.Width}x{info.Height} {format}.", "output");
        var (width, height) = file.Size;
        Limits.CheckPixels("AVIF picture", width, height);
        if ((long)width * height * ImageInfo.BytesPerPixel(format) > int.MaxValue) throw AvifFile.Damaged($"a picture of {width}x{height} is too large");
        bool transform = options?.ApplyTransforms == true && (file.Orientation != 1 || file.CleanAperture is { } part && part != (0, 0, width, height));
        await _kernels.EnsureKernelsAsync();
        if (options?.DisplayHeadroom != null)
        {
            if ((long)width * height * 8 > int.MaxValue) throw new NotSupportedException($"AVIF: a gain map is not applied to a picture of {width}x{height} here.");
            await _tone.EnsureKernelsAsync();
        }
        var frames = file.Frames();

        if (!file.Animated)
        {
            if (want != null && !want(0)) return info;
            cancellationToken.ThrowIfCancellationRequested();
            (int, int) map = default;
            if (options?.DisplayHeadroom is { } display && file.HasGainMap && file.ToneMap is var numbers && AvifToneMapper.Goal(numbers, display, default, default, null, null).Weight != 0)
                map = await DecodeMapAsync(file, size => _map.Ensure(size), PixelFormat.Rgba16);
            var shown = file.Shown(options?.PrimaryItemOnly == true);
            var colour = await DecodeItemAsync(file, shown.Item, alpha: false, options?.Layer);
            (Av1PictureFormat, ArrayView<byte>)? alpha = shown.Alpha == null ? null : await DecodeItemAsync(file, shown.Alpha, alpha: true, options?.Layer);
            await EnsureMatrixAsync(file.Nclx, colour.Format);
            Convert(file, colour, alpha, shown.Premultiplied, given ?? _stageOut.Ensure(bytes), format, transform, options, map);
            await _accelerator.SynchronizeAsync();
            if (onFrame != null) await onFrame(frames[0]);
            return info;
        }

        var track = file.ColorTrack!;
        var second = file.AlphaTrack;
        if (second != null && second.Samples.Count < track.Samples.Count) throw AvifFile.Damaged($"{second.Samples.Count} pictures with alpha for {track.Samples.Count} frames");
        var decoder = _colour ??= new Av1DecoderGpu(_accelerator);
        var alphaDecoder = second == null ? null : _alpha ??= new Av1DecoderGpu(_accelerator);
        decoder.Limits = Limits;
        if (alphaDecoder != null) alphaDecoder.Limits = Limits;
        decoder.Reset();
        alphaDecoder?.Reset();
        int next = 0;   // the frame the decoders are ready for
        for (int k = 0; k < frames.Length; k++)
        {
            if (want != null && !want(k)) continue;
            // from the last frame decoding can start at, unless it is behind what has been decoded
            int from = k;
            while (from > 0 && !(track.Samples[from].IsSync && (second == null || second.Samples[from].IsSync))) from--;
            for (int j = Math.Max(from, next); j <= k; j++)
            {
                cancellationToken.ThrowIfCancellationRequested();
                var colour = await SampleAsync(decoder, track, j, j == from || j == 0);
                var alpha = alphaDecoder == null ? default : await SampleAsync(alphaDecoder, second!, j, j == from || j == 0);
                if (j < k) continue;
                if (colour is not { } c || alphaDecoder != null && alpha is null) throw AvifFile.Damaged($"frame {k} shows no picture");
                if (c.Format.Width != width || c.Format.Height != height) throw AvifFile.Damaged($"frame {k} is {c.Format.Width}x{c.Format.Height}, the track {width}x{height}");
                await EnsureMatrixAsync(file.Nclx, c.Format);
                Convert(file, (c.Format, c.Planes), alpha is { } a ? (a.Format, a.Planes) : null, file.Premultiplied, given ?? _stageOut.Ensure(bytes), format, transform, options, default);
                await _accelerator.SynchronizeAsync();
                if (onFrame != null) await onFrame(frames[k]);
            }
            next = k + 1;
        }
        return info;
    }

    /// <summary>Decode a sample; where decoding starts, the configuration's sequence header goes first (a sample may leave it out).</summary>
    private static async Task<(Av1PictureFormat Format, ArrayView1D<byte, Stride1D.Dense> Planes)?> SampleAsync(Av1DecoderGpu decoder, Container.Mp4.Mp4Track track, int k, bool start)
    {
        if (start)
        {
            if (Av1Packets.ConfigObus(track.SampleEntryBoxes.GetValueOrDefault("av1C")) is { } config) await DecodePacketAsync(decoder, config);
        }
        return await DecodePacketAsync(decoder, track.Samples[k].Data);
    }

    private static void CheckFrame(AvifFile file, int frameIndex)
    {
        int count = file.Animated ? file.ColorTrack!.Samples.Count : 1;
        if (frameIndex < 0 || frameIndex >= count) throw new ArgumentOutOfRangeException(nameof(frameIndex), $"The file has {count} frame(s).");
    }

    private async Task<ImageInfo> DecodeToStageAsync(AvifFile file, int frameIndex, PixelFormat format, AvifDecodeOptions? options)
    {
        CheckFrame(file, frameIndex);
        return await DecodeFramesCoreAsync(file, null, null, k => k == frameIndex, format, options, default);
    }

    // ------------------------------------------------------------------
    // ArrayView1D overloads
    // ------------------------------------------------------------------

    /// <summary>The facts about an AVIF file that is on the accelerator (nothing is decoded). They give the size of the output view for the decoding functions.</summary>
    public async Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, AvifDecodeOptions? options = null) => InfoOf(await OpenAsync(file, fileLength), options);

    /// <summary>Everything the container says about an AVIF file that is on the accelerator; with <paramref name="options"/>, about what decoding with them gives.</summary>
    public async Task<AvifFileInfo> ReadFileInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, AvifDecodeOptions? options = null) => FactsOf(await OpenAsync(file, fileLength), options);

    /// <summary>The numbers of the gain map of an AVIF file that is on the accelerator; null when it has none.</summary>
    public async Task<AvifGainMapInfo?> ReadGainMapInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => GainMapOf(await OpenAsync(file, fileLength));

    /// <summary>
    /// Decode the gain map itself, as it is stored, of an AVIF file that is on the accelerator. <paramref name="output"/> receives its RGBA pixels: width * height * 4 bytes of the size
    /// <see cref="ReadGainMapInfoAsync(ArrayView1D{byte, Stride1D.Dense}, int)"/> gives, twice that for <see cref="PixelFormat.Rgba16"/>. To have it applied, decode with
    /// <see cref="AvifDecodeOptions.DisplayHeadroom"/>.
    /// </summary>
    /// <exception cref="InvalidOperationException">The file has no gain map.</exception>
    public async Task<AvifGainMapInfo> DecodeGainMapAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
        => await DecodeMapIntoAsync(await OpenAsync(file, fileLength), output, format);

    /// <summary>The colour profile, EXIF and XMP of an AVIF file that is on the accelerator.</summary>
    public async Task<AvifMetadata> ReadMetadataAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => MetadataOf(await OpenAsync(file, fileLength));

    /// <summary>The frames of an AVIF file that is on the accelerator; a still picture is one.</summary>
    public async Task<ImageFrameInfo[]> ReadFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => (await OpenAsync(file, fileLength)).Frames();

    /// <summary>How often an AVIF file that is on the accelerator plays: 0 = without end, n = n times, -1 = it does not say (browsers play it without end) or is a still picture.</summary>
    public async Task<int> ReadLoopCountAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => (await OpenAsync(file, fileLength)).Plays;

    /// <summary>
    /// Decode an AVIF file that is on the accelerator (the first frame of a sequence) into a caller-owned pixel view.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="output">Receives the pixels; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes of the info with the same <paramref name="options"/>.</param>
    /// <param name="format">Pixel layout; <see cref="PixelFormat.Rgba16"/> keeps what pictures of 10 and 12 bits have.</param>
    /// <param name="options">Decode options.</param>
    /// <returns>The facts about the image.</returns>
    /// <exception cref="ImageDecodeException">The file is damaged.</exception>
    /// <exception cref="NotSupportedException">The file needs something that is not implemented.</exception>
    public Task<ImageInfo> DecodeAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8,
        AvifDecodeOptions? options = null)
        => DecodeFrameAsync(file, fileLength, 0, output, format, options);

    /// <summary>Decode frame <paramref name="frameIndex"/> of an AVIF file that is on the accelerator into a caller-owned pixel view (decoding starts at the last key frame before it).</summary>
    public async Task<ImageInfo> DecodeFrameAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int frameIndex, ArrayView1D<byte, Stride1D.Dense> output,
        PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null)
    {
        var avif = await OpenAsync(file, fileLength);
        CheckFrame(avif, frameIndex);
        return await DecodeFramesCoreAsync(avif, output, null, k => k == frameIndex, format, options, default);
    }

    /// <summary>
    /// Decode the frames of an AVIF file that is on the accelerator in one pass: <paramref name="onFrame"/> is awaited for each frame <paramref name="want"/> accepts
    /// (null: every frame), in order, while <paramref name="canvas"/> holds it. A still picture is one frame.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="canvas">Receives each wanted frame; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="onFrame">Reads the canvas (copies it, queues kernels on it) and does not call this decoder.</param>
    /// <param name="want">Which frame indexes are wanted; a pure predicate. Only frames the wanted ones need are decoded.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <param name="options">Decode options.</param>
    /// <param name="cancellationToken">Checked before each frame.</param>
    /// <returns>The facts about the image.</returns>
    public async Task<ImageInfo> DecodeFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> canvas, Func<ImageFrameInfo, Task> onFrame,
        Func<int, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        return await DecodeFramesCoreAsync(await OpenAsync(file, fileLength), canvas, onFrame, want, format, options, cancellationToken);
    }

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>The facts about a managed AVIF file (nothing is decoded).</summary>
    public Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file, AvifDecodeOptions? options = null) => Task.FromResult(InfoOf(Open(file), options));

    /// <summary>Everything the container says about a managed AVIF file; with <paramref name="options"/>, about what decoding with them gives.</summary>
    public Task<AvifFileInfo> ReadFileInfoAsync(ReadOnlyMemory<byte> file, AvifDecodeOptions? options = null) => Task.FromResult(FactsOf(Open(file), options));

    /// <summary>The numbers of a managed AVIF file's gain map; null when it has none.</summary>
    public Task<AvifGainMapInfo?> ReadGainMapInfoAsync(ReadOnlyMemory<byte> file) => Task.FromResult(GainMapOf(Open(file)));

    /// <summary>Decode the gain map itself of a managed AVIF file, as it is stored.</summary>
    /// <exception cref="InvalidOperationException">The file has no gain map.</exception>
    public async Task<DecodedImage> DecodeGainMapAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8)
    {
        var info = PictureOf(await DecodeMapToStageAsync(Open(file), format));
        return new DecodedImage(info, await DeviceTransfer.DownloadAsync(_stageOut.View, info.GetPixelBufferSize(format)), format);
    }

    /// <summary>The colour profile, EXIF and XMP of a managed AVIF file.</summary>
    public Task<AvifMetadata> ReadMetadataAsync(ReadOnlyMemory<byte> file) => Task.FromResult(MetadataOf(Open(file)));

    /// <summary>The frames of a managed AVIF file; a still picture is one.</summary>
    public Task<ImageFrameInfo[]> ReadFramesAsync(ReadOnlyMemory<byte> file) => Task.FromResult(Open(file).Frames());

    /// <summary>How often a managed AVIF file plays: 0 = without end, n = n times, -1 = it does not say (browsers play it without end) or is a still picture.</summary>
    public Task<int> ReadLoopCountAsync(ReadOnlyMemory<byte> file) => Task.FromResult(Open(file).Plays);

    /// <summary>
    /// Decode a managed AVIF file (the first frame of a sequence); the pixels come back as a managed array (in a browser prefer the <see cref="TypedArray"/> overload).
    /// </summary>
    public Task<DecodedImage> DecodeAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null) => DecodeFrameAsync(file, 0, format, options);

    /// <summary>Decode frame <paramref name="frameIndex"/> of a managed AVIF file.</summary>
    public async Task<DecodedImage> DecodeFrameAsync(ReadOnlyMemory<byte> file, int frameIndex, PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null)
    {
        var info = await DecodeToStageAsync(Open(file), frameIndex, format, options);
        return new DecodedImage(info, await DeviceTransfer.DownloadAsync(_stageOut.View, info.GetPixelBufferSize(format)), format);
    }

    /// <summary>Decode the frames of a managed AVIF file in one pass: each wanted one comes to <paramref name="onFrame"/> as a managed array.</summary>
    public async Task<ImageInfo> DecodeFramesAsync(ReadOnlyMemory<byte> file, Func<ImageFrameInfo, DecodedImage, Task> onFrame, Func<int, bool>? want = null,
        PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var avif = Open(file);
        var info = InfoOf(avif, options);
        long bytes = info.GetPixelBufferSize(format);
        return await DecodeFramesCoreAsync(avif, null, async frame => await onFrame(frame, new DecodedImage(info, await DeviceTransfer.DownloadAsync(_stageOut.View, bytes), format)),
            want, format, options, cancellationToken);
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: the pixels stay in JS)
    // ------------------------------------------------------------------

    /// <summary>The facts about an AVIF file held in a JS typed array.</summary>
    [SupportedOSPlatform("browser")]
    public Task<ImageInfo> ReadInfoAsync(TypedArray file, AvifDecodeOptions? options = null) => Task.FromResult(InfoOf(Open(file), options));

    /// <summary>Everything the container says about an AVIF file held in a JS typed array; with <paramref name="options"/>, about what decoding with them gives.</summary>
    [SupportedOSPlatform("browser")]
    public Task<AvifFileInfo> ReadFileInfoAsync(TypedArray file, AvifDecodeOptions? options = null) => Task.FromResult(FactsOf(Open(file), options));

    /// <summary>The numbers of the gain map of an AVIF file held in a JS typed array; null when it has none.</summary>
    [SupportedOSPlatform("browser")]
    public Task<AvifGainMapInfo?> ReadGainMapInfoAsync(TypedArray file) => Task.FromResult(GainMapOf(Open(file)));

    /// <summary>Decode the gain map itself of an AVIF file held in a JS typed array, as it is stored (browser accelerators only). The caller disposes the result.</summary>
    /// <exception cref="InvalidOperationException">The file has no gain map.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeGainMapAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8)
    {
        var info = PictureOf(await DecodeMapToStageAsync(Open(file), format));
        return new DecodedImageJS(info, await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, info.GetPixelBufferSize(format)), format);
    }

    /// <summary>The colour profile, EXIF and XMP of an AVIF file held in a JS typed array.</summary>
    [SupportedOSPlatform("browser")]
    public Task<AvifMetadata> ReadMetadataAsync(TypedArray file) => Task.FromResult(MetadataOf(Open(file)));

    /// <summary>The frames of an AVIF file held in a JS typed array; a still picture is one.</summary>
    [SupportedOSPlatform("browser")]
    public Task<ImageFrameInfo[]> ReadFramesAsync(TypedArray file) => Task.FromResult(Open(file).Frames());

    /// <summary>How often an AVIF file held in a JS typed array plays: 0 = without end, n = n times, -1 = it does not say or is a still picture.</summary>
    [SupportedOSPlatform("browser")]
    public Task<int> ReadLoopCountAsync(TypedArray file) => Task.FromResult(Open(file).Plays);

    /// <summary>
    /// Decode an AVIF file held in a JS typed array (browser accelerators only; the first frame of a sequence). The pixels come back as a JS <see cref="Uint8Array"/>
    /// and never enter the .NET heap. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public Task<DecodedImageJS> DecodeAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null) => DecodeFrameAsync(file, 0, format, options);

    /// <summary>Decode frame <paramref name="frameIndex"/> of an AVIF file held in a JS typed array (browser accelerators only). The caller disposes the result.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeFrameAsync(TypedArray file, int frameIndex, PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null)
    {
        var info = await DecodeToStageAsync(Open(file), frameIndex, format, options);
        return new DecodedImageJS(info, await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, info.GetPixelBufferSize(format)), format);
    }

    /// <summary>
    /// Decode the frames of an AVIF file held in a JS typed array in one pass (browser accelerators only): each wanted one comes to <paramref name="onFrame"/> as a JS
    /// <see cref="Uint8Array"/>, which the callback disposes.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> DecodeFramesAsync(TypedArray file, Func<ImageFrameInfo, DecodedImageJS, Task> onFrame, Func<int, bool>? want = null,
        PixelFormat format = PixelFormat.Rgba8, AvifDecodeOptions? options = null, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onFrame);
        var avif = Open(file);
        var info = InfoOf(avif, options);
        long bytes = info.GetPixelBufferSize(format);
        return await DecodeFramesCoreAsync(avif, null, async frame => await onFrame(frame, new DecodedImageJS(info, await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, bytes), format)),
            want, format, options, cancellationToken);
    }

    /// <summary>Release the AV1 decoders and buffers.</summary>
    public void Dispose()
    {
        _colour?.Dispose();
        _alpha?.Dispose();
        _stageOut.Dispose();
        _rgba.Dispose();
        _gridColour.Dispose();
        _gridAlpha.Dispose();
        _noAlpha.Dispose();
        _deep.Dispose();
        _map.Dispose();
        _tone.Dispose();
        _curved.Dispose();
        _transform.Dispose();
        _computed.Dispose();
        _computedAlpha.Dispose();
        foreach (var input in _inputs) input.Dispose();
    }
}

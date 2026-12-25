// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AVIF encoder (AV1 Image File Format): RGBA with 8 or 16 bits a channel to a still picture or an animation. The pixels become full range YUV, by default 4:2:0 with 8 bits
// and BT.601's matrix, as libavif makes them, or luma alone when the picture is grey; alpha, when a pixel has any transparency, is a second picture of luma alone. The AV1
// encoder that also writes this library's AV1 videos codes them. An animation codes its frames against each other; a still picture may be a grid of pictures.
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
    internal const int DefaultMatrix = 6;
    /// <summary>A temporal unit begins with its delimiter (an OBU without contents), which this file format leaves out.</summary>
    private const int DelimiterBytes = 2;
    /// <summary>A frame of an animation of which more than so many percent is new is coded without the others.</summary>
    private const int MostIntraPercent = 50;

    private readonly Accelerator _accelerator;
    private readonly AvifEncodeKernels _kernels;
    private readonly LaunchPacer _pacer;
    private readonly StageBuffer<byte> _stageIn, _stageSecond, _stageOut, _planes, _unit, _head;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _found;
    private Av1InterFrameEncoderGpu? _colour, _alpha;
    private AvifGainMapMaker? _maker;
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
        _stageSecond = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _planes = new StageBuffer<byte>(accelerator);
        _unit = new StageBuffer<byte>(accelerator);
        _head = new StageBuffer<byte>(accelerator);
        _found = accelerator.Allocate1D<int>(1);
    }

    /// <summary>
    /// Compile and load every kernel still pictures use, with <paramref name="animations"/> those of animations too, so the first encode does not wait for them (in a
    /// browser they take tens of seconds the first time). <paramref name="gainMaps"/>: also those that make a gain map of two pictures.
    /// </summary>
    public async Task WarmUpAsync(bool animations = false, bool gainMaps = false)
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);   // one release for the whole warm-up
        await _kernels.EnsureKernelsAsync();
        await Coder(ref _colour, animations, default).WarmUpAsync();
        if (gainMaps) await (_maker ??= new(_accelerator)).EnsureKernelsAsync();
    }

    private Av1InterFrameEncoderGpu Coder(ref Av1InterFrameEncoderGpu? coder, bool animated, Av1StreamFormat format)
    {
        coder ??= VideoFileEncoderGpu.NewAv1Encoder(_accelerator);
        coder.KeyFramesOnly = !animated;
        // levels by their price, as files have them, but not in layers: there the last one pays for what the first leaves out (2026-12-25: 1822 bytes against 1794 at 44.5 dB)
        bool layered = format.SpatialLayers > 1;
        (coder.IntraTrim, coder.IntraLambdaDivisor) = layered ? (false, Av1InterFrameEncoderGpu.DefaultIntraLambdaDivisor) : (true, VideoFileEncoderGpu.Av1IntraLambdaDivisor);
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
        var o = options ?? new();
        var (columns, rows, cellWidth, cellHeight) = CellsOf(width, height, o);
        long pictures = Math.Max(pictureCount, columns * rows);
        if (o.BitDepth == 16) pictures *= 2;
        pictures *= 1 + (o.LayerQualities?.Count ?? 0);
        return AvifWriter.MaxHead(checked((int)pictures), o)
            + pictures * ((long)Av1KeyframeEncoderGpu.MaxEncodedSize(cellWidth, cellHeight, ChromaOf(o)) + Av1KeyframeEncoderGpu.GetMaxEncodedSize(cellWidth, cellHeight));
    }

    /// <summary>A size no file of a picture with a gain map exceeds (<see cref="EncodeWithGainMapAsync(ArrayView1D{byte, Stride1D.Dense}, ArrayView1D{byte, Stride1D.Dense}, int, int, ArrayView1D{byte, Stride1D.Dense}, AvifEncodeOptions?, AvifGainMapOptions?)"/>).</summary>
    public static long GetMaxEncodedSize(int width, int height, AvifEncodeOptions? options, AvifGainMapOptions gainMap)
    {
        ArgumentNullException.ThrowIfNull(gainMap);
        gainMap.Validate();
        int scale = gainMap.Scale;
        return GetMaxEncodedSize(width, height, 1, options) + (gainMap.AlternateIccProfile?.Length ?? 0)
            + GetMaxEncodedSize((width + scale - 1) / scale, (height + scale - 1) / scale, 1, OfMap(options ?? new(), gainMap));
    }

    /// <summary>
    /// How a gain map is coded: as a picture whose numbers are no colours, so without primaries and a curve. In a grid when the picture itself may be one and the map needs it.
    /// </summary>
    private static AvifEncodeOptions OfMap(AvifEncodeOptions o, AvifGainMapOptions g) => new()
    {
        InputFormat = PixelFormat.Rgba16, Quality = g.Quality, BitDepth = g.BitDepth, Chroma = g.Chroma, MatrixCoefficients = DefaultMatrix, ColorPrimaries = 2, TransferCharacteristics = 2,
        GridColumns = (o.GridColumns, o.GridRows) == (1, 1) ? 1 : 0, GridRows = (o.GridColumns, o.GridRows) == (1, 1) ? 1 : 0,
    };

    /// <summary>The AV1 quantizer index of a quality: libavif's quantizer (0 to 63) in AV1 encoders' table. 100 is 0, which is lossless, as there.</summary>
    internal static int QIndex(int quality) => quality == 100 ? 0 : VideoFileEncodeOptions.QIndexFromCrf(((100 - quality) * 63 + 50) / 100);

    /// <summary>The matrix of pictures with colours.</summary>
    private static int MatrixOf(AvifEncodeOptions o) => o.MatrixCoefficients ?? (o.Lossless ? 0 : DefaultMatrix);

    /// <summary>The chroma format of pictures with colours.</summary>
    private static ChromaSampling ChromaOf(AvifEncodeOptions o) => o.Chroma ?? (MatrixOf(o) is 0 or 16 ? ChromaSampling.Yuv444 : ChromaSampling.Yuv420);

    /// <summary>The grid's columns and rows and the size of its cells; 1, 1 and the picture's without one.</summary>
    internal static (int Columns, int Rows, int Width, int Height) CellsOf(int width, int height, AvifEncodeOptions o)
    {
        // (a cell begins where a chroma sample does)
        int subX = ChromaOf(o).SubsamplingX(), subY = ChromaOf(o).SubsamplingY(), columns = o.GridColumns, rows = o.GridRows;
        int Cell(int size, int count, int sub) => count == 1 ? size : ((size + count - 1) / count + sub) >> sub << sub;
        if (columns == 0 || rows == 0)
        {
            // the fewest cells a level 5.1 decoder takes; of as many, the squarest
            const int widest = 8192, highest = 4352, largest = 8912896;
            (int Cells, int Long) best = (int.MaxValue, 0);
            for (int c = 1; c <= 256; c++)
                for (int r = 1; r <= 256; r++)
                {
                    int w = Cell(width, c, subX), h = Cell(height, r, subY);
                    if (w > widest || h > highest || (long)w * h > largest) continue;
                    var found = (c * r, Math.Max(w, h));
                    if (found.CompareTo(best) < 0) (best, columns, rows) = (found, c, r);
                    break;
                }
        }
        return (columns, rows, Cell(width, columns, subX), Cell(height, rows, subY));
    }

    private static void Check(long available, int width, int height, int count, bool animated, AvifEncodeOptions o)
    {
        if (width <= 0 || width > 65535) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0 || height > 65535) throw new ArgumentOutOfRangeException(nameof(height));
        if (count <= 0) throw new ArgumentOutOfRangeException("pictureCount", "At least one frame.");
        if (o.InputFormat is not (PixelFormat.Rgba8 or PixelFormat.Rgba16)) throw new ArgumentOutOfRangeException(nameof(o), "InputFormat is Rgba8 or Rgba16.");
        long picture = (long)width * height * ImageInfo.BytesPerPixel(o.InputFormat), need = picture * count;
        if (picture > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "A picture's pixels take 2 GB at most.");
        if (available < need) throw new ArgumentException($"rgba must hold {need} bytes for {count} picture(s) of {width}x{height}.", animated ? "rgbaFrames" : "rgba");
        if (o.Quality is < 0 or > 100 || o.AlphaQuality is < 0 or > 100) throw new ArgumentOutOfRangeException(nameof(o), "Quality and AlphaQuality must be 0..100.");
        if (o.Orientation is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(o), "Orientation must be 1..8.");
        if (o.ColorPrimaries is < 0 or > 255 || o.TransferCharacteristics is < 0 or > 255) throw new ArgumentOutOfRangeException(nameof(o), "ColorPrimaries and TransferCharacteristics must be 0..255.");
        if (o.BitDepth is not (8 or 10 or 12 or 16)) throw new ArgumentOutOfRangeException(nameof(o), "BitDepth is 8, 10, 12 or 16.");
        if (o.TileSize is < 1 or > 64) throw new ArgumentOutOfRangeException(nameof(o), "TileSize is 1 .. 64 superblocks.");
        int matrix = MatrixOf(o);
        if (o.BitDepth == 16 && (!o.Lossless || matrix != 0 || o.AlphaQuality != null || o.InputFormat != PixelFormat.Rgba16 || animated))
            throw new ArgumentException("A BitDepth of 16 is for lossless still pictures (Lossless, without AlphaQuality and with MatrixCoefficients 0 or null) from Rgba16; take 12 for others.", nameof(o));
        var chroma = ChromaOf(o);
        if (matrix is not (0 or 8 or 16) && (matrix == 2 || AvifPixelKernels.LumaWeights(matrix, o.ColorPrimaries) == null))
            throw new ArgumentOutOfRangeException(nameof(o), $"MatrixCoefficients {matrix}{(matrix == 12 ? $" with the primaries {o.ColorPrimaries}" : "")} cannot be written.");
        if (chroma is not (ChromaSampling.Yuv420 or ChromaSampling.Yuv422 or ChromaSampling.Yuv444)) throw new ArgumentOutOfRangeException(nameof(o), "Chroma is 4:2:0, 4:2:2 or 4:4:4.");
        if (matrix is 0 or 16 && chroma != ChromaSampling.Yuv444) throw new ArgumentException($"MatrixCoefficients {matrix} needs 4:4:4.", nameof(o));
        if (matrix == 16 && o.BitDepth == 8) throw new ArgumentException("MatrixCoefficients 16 (YCgCo-Re) needs two bits more than the colours have: a BitDepth of 10 or 12.", nameof(o));
        if (o.Lossless && matrix is not (0 or 16)) throw new ArgumentException($"Lossless needs MatrixCoefficients 0 (R, G and B themselves) or 16 (YCgCo-Re), not {matrix}.", nameof(o));
        GrainOf(o, width, height, matrix, chroma, monochrome: false);   // (throws where the options do not go together)
        Av1GrainEstimatorGpu.Check(o.DenoiseLevel, nameof(AvifEncodeOptions.DenoiseLevel), o.FilmGrainIso != null || o.FilmGrain != null, o.Lossless || o.Quality == 100);
        if (o.LayerQualities is { Count: > 0 } layers)
        {
            if (layers.Count > 3 || layers.Any(q => q is < 0 or > 100)) throw new ArgumentOutOfRangeException(nameof(o), "LayerQualities has up to three qualities of 0..100.");
            if (animated) throw new ArgumentException("An animation has no layers.", nameof(o));
            if (o.BitDepth == 16) throw new ArgumentException("A picture with 16 bits a sample has no layers.", nameof(o));
        }
        if (o.GridColumns is < 0 or > 256 || o.GridRows is < 0 or > 256) throw new ArgumentOutOfRangeException(nameof(o), "GridColumns and GridRows are 1..256, or 0 for as many as are needed.");
        if (animated && (o.GridColumns != 1 || o.GridRows != 1)) throw new ArgumentException("An animation has no grid.", nameof(o));
        var (columns, rows, cellWidth, cellHeight) = CellsOf(width, height, o);
        if (columns * rows > 1)
        {
            // (what MIAF, ISO/IEC 23000-22, wants of a grid)
            if (cellWidth < 64 || cellHeight < 64 || (columns - 1) * cellWidth >= width || (rows - 1) * cellHeight >= height)
                throw new ArgumentException($"A grid of {columns}x{rows} cells of {cellWidth}x{cellHeight} for {width}x{height} pixels: a cell has at least 64x64 of them, and each must show some.", nameof(o));
            if ((width & chroma.SubsamplingX() | height & chroma.SubsamplingY()) != 0)
                throw new ArgumentException($"A grid with {(chroma == ChromaSampling.Yuv420 ? "4:2:0 shows an even number of columns and rows" : "4:2:2 shows an even number of columns")}: set Chroma to 4:4:4.", nameof(o));
        }
        if (!animated) return;
        if (o.LoopCount < 0) throw new ArgumentOutOfRangeException(nameof(o), "LoopCount must not be negative.");
        if (o.FrameDelaysMs is null && o.FrameDelayMs is < 1 or > 655350) throw new ArgumentOutOfRangeException(nameof(o), "FrameDelayMs must be 1..655350.");
        if (o.FrameDelaysMs is not { } delays) return;
        if (delays.Count != count) throw new ArgumentException($"FrameDelaysMs has {delays.Count} entries for {count} frame(s).", nameof(o));
        foreach (int d in delays) if (d is < 1 or > 655350) throw new ArgumentOutOfRangeException(nameof(o), "Frame delays must be 1..655350 ms.");
    }

    /// <summary>The film grain table of the options (null: none).</summary>
    private static Av1FilmGrainTable? GrainOf(AvifEncodeOptions o, int width, int height, int matrix, ChromaSampling chroma, bool monochrome) => Av1FilmGrainTable.Of(o.FilmGrainIso, o.FilmGrain,
        nameof(AvifEncodeOptions.FilmGrainIso), nameof(AvifEncodeOptions.FilmGrain), o.Lossless || o.Quality == 100, width, height, o.TransferCharacteristics, fullRange: true, rgb: matrix == 0, monochrome, chroma);

    /// <summary>A profile for RGB pixels: a file of luma alone cannot have one.</summary>
    private static bool IsRgbProfile(byte[]? icc) => icc is { Length: >= 20 } && icc.AsSpan(16, 4).SequenceEqual("RGB "u8);

    // ------------------------------------------------------------------
    // Encoding
    // ------------------------------------------------------------------

    /// <summary>Codes the pictures into <see cref="_coded"/>, and behind them the gain map there may be; returns the file's bytes in front of them.</summary>
    private async Task<byte[]> CodeAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int count, bool animated, AvifEncodeOptions o, Func<Task<AvifWrittenMap>>? codeMap = null)
    {
        _codedLength = 0;
        int[]? delays = !animated ? null : o.FrameDelaysMs?.ToArray() ?? Enumerable.Repeat(o.FrameDelayMs, count).ToArray();
        var (storage, colours, alphas) = await CodePicturesAsync(pictures, width, height, delays, count, o);
        var map = codeMap == null ? null : await codeMap();
        await LayOutAsync(colours, alphas, storage.Layers, new[] { storage.LowColour, storage.LowAlpha, map?.Stream });
        byte[] head = AvifWriter.Head(width, height, storage, colours, alphas, _codedLength, o.Orientation ?? AvifWriter.OrientationOf(o.Exif), delays, o, map);
        if ((long)head.Length + _codedLength > int.MaxValue) throw new InvalidOperationException("The file would exceed 2 GB.");
        return head;
    }

    /// <summary>Codes a gain map's picture behind the others in <see cref="_coded"/>.</summary>
    private async Task<AvifWrittenMap> CodeMapAsync(ArrayView1D<byte, Stride1D.Dense> map, AvifEncodeOptions o, AvifGainMapInfo info)
    {
        Check(map.Length, info.Width, info.Height, 1, false, o);
        var (storage, stream, _) = await CodePicturesAsync(map, info.Width, info.Height, null, 1, o, withAlpha: false);
        return new AvifWrittenMap(storage, stream, o, info);
    }

    /// <summary>Codes the frames of an animation (<paramref name="delays"/>: their milliseconds) or a still picture behind what there is in <see cref="_coded"/>.</summary>
    private async Task<(AvifStorage Storage, AvifStream Colours, AvifStream? Alphas)> CodePicturesAsync(ArrayView1D<byte, Stride1D.Dense> pictures, int width, int height, int[]? delays, int count,
        AvifEncodeOptions o, bool withAlpha = true)
    {
        bool animated = delays != null;
        await _kernels.EnsureKernelsAsync();
        // what is coded one after the other: the frames, or the cells of a grid
        var (columns, rows, cellWidth, cellHeight) = CellsOf(width, height, o);
        int parts = animated ? count : columns * rows, pixelBytes = ImageInfo.BytesPerPixel(o.InputFormat);
        var format = new AvifPlanesFormat(o.InputFormat, o.BitDepth == 16 ? 12 : o.BitDepth, MatrixOf(o), o.ColorPrimaries, ChromaOf(o), o.BitDepth == 16 ? AvifPart.Upper12 : AvifPart.Whole);
        AvifPlanesArg arg = default;
        ArrayView1D<byte, Stride1D.Dense> planes = default;
        void Prepare()
        {
            arg = AvifEncodeKernels.Arguments(cellWidth, cellHeight, format, out long length);
            planes = _planes.Ensure(length);
        }
        void Convert(int k)
        {
            var (view, first) = PngEncoderGpu.PicturesFrom(pictures, animated ? k : 0, 1, (long)width * height * pixelBytes, pixelBytes);
            int x = animated ? 0 : k % columns * cellWidth, y = animated ? 0 : k / columns * cellHeight;
            arg.First = first + y * width + x;
            (arg.Stride, arg.LastX, arg.LastY) = (width, Math.Min(cellWidth, width - x) - 1, Math.Min(cellHeight, height - y) - 1);
            _kernels.Planes(view, planes, _found.View, arg);
        }
        // whether there is colour and transparency at all counts for all frames
        Prepare();
        _found.View.MemSetToZero();
        for (int k = 0; k < parts; k++)
        {
            Convert(k);
            await _pacer.LaunchedAsync();
        }
        int found = (await _found.View.CopyToHostAsync())[0];
        bool grey = (found & AvifEncodeKernels.Coloured) == 0 && !IsRgbProfile(o.IccProfile), transparent = withAlpha && (found & AvifEncodeKernels.Transparent) != 0;
        bool again = parts > 1;
        if (grey && format.Matrix is 0 or 16)
        {
            // a stream without chroma has no matrix of those; its luma is the grey itself with any other one (and YCgCo-Re's two bits more are of no use to it)
            again |= format.Matrix == 16;
            format = format with { Matrix = DefaultMatrix, BitDepth = format.Matrix == 16 ? format.BitDepth - 2 : format.BitDepth };
            Prepare();
        }

        // the layers' quantizers but for the last one's, which is that of the picture
        int[] rougher = o.LayerQualities?.Select(QIndex).ToArray() ?? System.Array.Empty<int>();
        // (the level a decoder must have depends on the pictures a second: layers are as many)
        int rate = delays == null ? 1 + rougher.Length : 1000, per = delays?.Min() ?? 1;
        var tiles = Av1Level.TileLayout(cellWidth, cellHeight, o.TileSize ?? VideoFileEncoderGpu.Av1TileSuperblocks, Av1TileLayout.HardwareDecoderMaxTiles, rate, per, Av1Level.MaximumParameters);
        int quality = o.Lossless ? 100 : o.Quality, quantizer = QIndex(quality), alphaQuantizer = QIndex(o.AlphaQuality ?? quality);
        var (colours, alphas) = await CodePartsAsync();
        AvifStream? lowColours = null, lowAlphas = null;
        if (o.BitDepth == 16)
        {
            // the lower bits, as pictures of their own
            (format, again) = (format with { BitDepth = 8, Part = AvifPart.Lower4 }, true);
            Prepare();
            (lowColours, lowAlphas) = await CodePartsAsync();
        }
        return (new(columns, rows, cellWidth, cellHeight, o.BitDepth == 16 ? 12 : format.BitDepth, format.Matrix, lowColours, lowAlphas, 1 + rougher.Length), colours, alphas);

        // codes the frames or cells in the format
        async Task<(AvifStream Colours, AvifStream? Alphas)> CodePartsAsync()
        {
            int size = format.SampleBytes, pixels = cellWidth * cellHeight * size;
            int chroma = ((cellWidth + arg.SubsamplingX) >> arg.SubsamplingX) * ((cellHeight + arg.SubsamplingY) >> arg.SubsamplingY) * size;
            ArrayView1D<byte, Stride1D.Dense> y = planes.SubView(0, pixels), u = planes.SubView(arg.UAt, chroma), v = planes.SubView(arg.VAt, chroma), a = planes.SubView(arg.AlphaAt, pixels);
            bool manyFrames = animated || rougher.Length > 0;
            var grain = GrainOf(o, width, height, format.Matrix, format.Chroma, grey);
            using var denoiser = o.DenoiseLevel == null ? null
                : new Av1GrainEstimatorGpu(_accelerator, cellWidth, cellHeight, grey ? ChromaSampling.Yuv420 : format.Chroma, format.BitDepth, grey, fullRange: true);
            long shownAt = 0;
            var colourCoder = Coder(ref _colour, manyFrames, new Av1StreamFormat(grey, StillPicture: !manyFrames, FullRange: true, (o.ColorPrimaries, o.TransferCharacteristics, format.Matrix),
                format.BitDepth - 8, Chroma: grey ? ChromaSampling.Yuv420 : format.Chroma, SpatialLayers: 1 + rougher.Length, FilmGrain: grain != null || denoiser != null));
            var alphaCoder = transparent ? Coder(ref _alpha, manyFrames, new Av1StreamFormat(Monochrome: true, StillPicture: !manyFrames, FullRange: true, ExtraBits: format.BitDepth - 8,
                SpatialLayers: 1 + rougher.Length)) : null;
            AvifStream? colourStream = null, alphaStream = null;
            for (int k = 0; k < parts; k++)
            {
                if (again) Convert(k);
                if (denoiser != null) await denoiser.CleanAsync(k, y, u, v, o.DenoiseLevel!.Value);
                colourCoder.FilmGrain = denoiser != null ? denoiser.GrainOf(k) : grain?.At(TimeSpan.FromMilliseconds(shownAt), k);   // (each cell of a grid has a seed of its own too)
                shownAt += delays?[k] ?? 0;
                colourStream = await AddAsync(colourStream, colourCoder, y, u, v, grey, quantizer);
                if (alphaCoder != null) alphaStream = await AddAsync(alphaStream, alphaCoder, a, a, a, true, alphaQuantizer);
            }
            return (colourStream!, alphaStream);
        }

        // codes a picture, with its layers, and adds it to its stream
        async Task<AvifStream> AddAsync(AvifStream? stream, Av1InterFrameEncoderGpu coder, ArrayView1D<byte, Stride1D.Dense> first, ArrayView1D<byte, Stride1D.Dense> second,
            ArrayView1D<byte, Stride1D.Dense> third, bool monochrome, int q)
        {
            for (int layer = 0; layer < rougher.Length; layer++) stream = await AddFrameAsync(stream, coder, first, second, third, monochrome, rougher[layer], layer);
            return await AddFrameAsync(stream, coder, first, second, third, monochrome, q, rougher.Length);
        }

        async Task<AvifStream> AddFrameAsync(AvifStream? stream, Av1InterFrameEncoderGpu coder, ArrayView1D<byte, Stride1D.Dense> first, ArrayView1D<byte, Stride1D.Dense> second,
            ArrayView1D<byte, Stride1D.Dense> third, bool monochrome, int q, int layer)
        {
            var unit = _unit.Ensure(Av1KeyframeEncoderGpu.MaxEncodedSize(cellWidth, cellHeight, coder.Format.Chroma));
            // (a layer is always coded from the one before)
            int n = layer == 0 && (stream == null || !animated) ? 0 : await coder.EncodeFrameAsync(first, second, third, cellWidth, cellHeight, q, tiles, unit, layer > 0 ? 100 : MostIntraPercent);
            // the first one, or a new scene: more than the last frame that stands alone needed is no gain
            // (what a frame that stands alone shows better, those after it show better too: as in a film it has a finer quantizer)
            int keyQ = animated && rougher.Length == 0 ? VideoFileEncoderGpu.Av1KeyIndex(q, parts, format.BitDepth) : q;
            bool key = n == 0 || layer == 0 && n - DelimiterBytes > VideoFileEncoderGpu.Av1KeyBytesAt(stream!.Samples.FindLast(s => s.Key).Length, keyQ, q, format.BitDepth);
            if (key) n = await coder.EncodeKeyFrameAsync(first, second, third, cellWidth, cellHeight, keyQ, tiles, unit, rate, per);
            stream ??= new AvifStream(coder.KeyFrameHeaders(cellWidth, cellHeight, tiles, rate, per), monochrome, new());
            // (the header it has: the first that allows a frame as long as what is behind it)
            int header = !key ? -1 : stream.Headers.FindIndex(h => h.MaxFrameObuBytes >= n - h.Prefix.Length);
            if (key && header < 0) header = stream.Headers.Count - 1;
            stream.Samples.Add(new AvifSample(_codedLength, n - DelimiterBytes, key, header, key ? stream.Headers[header].Prefix.Length - DelimiterBytes : 0));
            await KeepAsync(unit, DelimiterBytes, n - DelimiterBytes);
            return stream;
        }
    }

    /// <summary>
    /// What can be said once all is coded: each stream gets one sequence header, that of the level its longest picture needs, and its av1C box. Where pictures began with another one, or have
    /// layers, <see cref="_coded"/> is written anew: layers in the order a reader wants them, all first ones, then all second ones, alpha before colours, each with its number.
    /// </summary>
    private async Task LayOutAsync(AvifStream colours, AvifStream? alphas, int layers, AvifStream?[] others)
    {
        var order = new List<(AvifStream Stream, int Index, int Layer)>();
        for (int layer = 0; layer < layers; layer++)
            for (int k = layer; k < colours.Samples.Count; k += layers)
            {
                if (alphas != null) order.Add((alphas, k, layer));
                order.Add((colours, k, layer));
            }
        foreach (var other in others)
            for (int k = 0; other != null && k < other.Samples.Count; k++) order.Add((other, k, -1));
        // (without layers as they are)
        if (layers == 1) order.Sort((a, b) => a.Stream.Samples[a.Index].From.CompareTo(b.Stream.Samples[b.Index].From));

        bool moves = layers > 1;
        var headers = new Dictionary<AvifStream, byte[]>(ReferenceEqualityComparer.Instance);
        foreach (var stream in order.Select(x => x.Stream).Distinct(ReferenceEqualityComparer.Instance).Cast<AvifStream>())
        {
            long longest = stream.Samples.Max(s => s.Length - s.HeaderLength);
            int header = stream.Headers.FindIndex(h => h.MaxFrameObuBytes >= longest);
            if (header < 0) header = stream.Headers.Count - 1;
            headers[stream] = stream.Headers[header].Prefix[DelimiterBytes..];
            stream.Configuration = Av1Isobmff.BuildAv1C(headers[stream]);
            moves |= stream.Samples.Any(s => s.Key && s.Header != header);
        }
        if (!moves) return;

        var starts = new MemoryStream();
        var copies = new List<(bool IsStart, int From, int To, int Length)>();
        long at = 0;
        foreach (var (stream, index, layer) in order)
        {
            var s = stream.Samples[index];
            int startAt = (int)starts.Length, from = s.From + s.HeaderLength, length = s.Length - s.HeaderLength;
            if (s.Key) starts.Write(headers[stream]);
            int headerLength = (int)starts.Length - startAt;
            if (layers > 1 && layer >= 0)
            {
                // the frame's OBU header with its extension: the layer
                starts.WriteByte(Av1ObuAssembleKernel.FrameObuHeaderByte | 4);
                starts.WriteByte((byte)(layer << 3));
                (from, length) = (from + 1, length - 1);
            }
            int startLength = (int)starts.Length - startAt;
            if (at + startLength + length > int.MaxValue) throw new InvalidOperationException("The file would exceed 2 GB.");
            if (startLength > 0) copies.Add((true, startAt, (int)at, startLength));
            copies.Add((false, from, (int)at + startLength, length));
            stream.Samples[index] = s with { From = (int)at, Length = startLength + length, HeaderLength = headerLength };
            at += startLength + length;
        }
        var start = _head.Ensure(starts.Length);
        DeviceTransfer.Upload(start, starts.ToArray());
        var laidOut = _accelerator.Allocate1D<byte>(at);
        foreach (var (isStart, from, to, length) in copies)
        {
            _kernels.Copy(isStart ? start : _coded!.View, laidOut.View, from, to, length);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        _coded!.Dispose();
        (_coded, _codedLength) = (laidOut, (int)at);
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
    /// Encode tightly packed RGBA (straight alpha, in the options' <see cref="AvifEncodeOptions.InputFormat"/>) that is on the accelerator; the file is written to <paramref name="output"/>. Returns its length. Throws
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

    // ------------------------------------------------------------------
    // Gain maps
    // ------------------------------------------------------------------

    private static void CheckGainMap(AvifEncodeOptions o)
    {
        // (a file has one group of pictures that stand for each other, and both want to be its first; libavif has the same limit)
        if (o.BitDepth == 16) throw new ArgumentException("A picture with a gain map has 12 bits at most.", nameof(o));
    }

    /// <summary>Checks both pictures and codes the file's; returns its head.</summary>
    private async Task<byte[]> CodeWithGainMapAsync(ArrayView1D<byte, Stride1D.Dense> rgba, ArrayView1D<byte, Stride1D.Dense> alternate, int width, int height, AvifEncodeOptions o, AvifGainMapOptions g)
    {
        var maker = _maker ??= new(_accelerator);
        await maker.EnsureKernelsAsync();
        // (made before anything is coded: pictures that cannot have one are found at once)
        var (map, info) = await maker.MakeAsync(rgba, alternate, width, height, o, g);
        return await CodeAsync(rgba, width, height, 1, false, o, () => CodeMapAsync(map, OfMap(o, g), info));
    }

    private static void Check(long available, long availableAlternate, int width, int height, AvifEncodeOptions o, AvifGainMapOptions g)
    {
        Check(available, width, height, 1, false, o);
        CheckGainMap(o);
        g.Validate();
        long need = (long)width * height * ImageInfo.BytesPerPixel(g.AlternateFormat);
        if (availableAlternate < need) throw new ArgumentException($"alternate must hold {need} bytes for a picture of {width}x{height}.", "alternate");
        foreach (int transfer in new[] { o.TransferCharacteristics, g.AlternateTransfer })
            if (AvifCurves.Light(transfer, 1) is null) throw new NotSupportedException($"AVIF: the transfer curve {transfer} of H.273 is not known here.");
        Check(long.MaxValue, (width + g.Scale - 1) / g.Scale, (height + g.Scale - 1) / g.Scale, 1, false, OfMap(o, g));
    }

    /// <summary>
    /// Encode a picture together with a second one of the same size and content for other displays, as a gain map (ISO 21496-1): <paramref name="rgba"/> (as <paramref name="options"/> say, usually
    /// for SDR displays) is what every reader shows, and one that knows gain maps makes <paramref name="alternate"/> (as <paramref name="gainMap"/> says, usually HDR) of it, or something between
    /// them, as the display allows. All on the accelerator; the file is written to <paramref name="output"/>. Returns its length.
    /// </summary>
    public async Task<int> EncodeWithGainMapAsync(ArrayView1D<byte, Stride1D.Dense> rgba, ArrayView1D<byte, Stride1D.Dense> alternate, int width, int height,
        ArrayView1D<byte, Stride1D.Dense> output, AvifEncodeOptions? options = null, AvifGainMapOptions? gainMap = null)
    {
        options ??= new();
        gainMap ??= new();
        Check(rgba.Length, alternate.Length, width, height, options, gainMap);
        return await AssembleAsync(await CodeWithGainMapAsync(rgba, alternate, width, height, options, gainMap), output);
    }

    /// <summary>
    /// Encode a picture with a gain map that there is already, from another file, say. <paramref name="map"/>: its pixels, RGBA in <paramref name="mapFormat"/> (alpha does not count), of the size
    /// <paramref name="info"/> has; its bit depth, chroma and grid are how the file stores it, the other numbers what it says of it.
    /// </summary>
    public async Task<int> EncodeWithGainMapAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, ArrayView1D<byte, Stride1D.Dense> map, PixelFormat mapFormat, AvifGainMapInfo info,
        int mapQuality, ArrayView1D<byte, Stride1D.Dense> output, AvifEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(info);
        options ??= new();
        Check(rgba.Length, width, height, 1, false, options);
        CheckGainMap(options);
        // (what this library's reader would refuse is not written)
        AvifToneMap.Read(AvifWriter.ToneItem(info));
        var ofMap = new AvifEncodeOptions
        {
            InputFormat = mapFormat, Quality = mapQuality, BitDepth = info.BitDepth, Chroma = info.Monochrome ? null : info.Chroma, MatrixCoefficients = DefaultMatrix, ColorPrimaries = 2,
            TransferCharacteristics = 2, GridColumns = info.GridColumns, GridRows = info.GridRows,
        };
        Check(map.Length, info.Width, info.Height, 1, false, ofMap);
        return await AssembleAsync(await CodeAsync(rgba, width, height, 1, false, options, () => CodeMapAsync(map, ofMap, info)), output);
    }

    /// <summary>Encode a managed picture with a second one for other displays as a gain map; returns the file (a terminal CPU sink; in a browser prefer the TypedArray overload).</summary>
    public async Task<byte[]> EncodeWithGainMapAsync(ReadOnlyMemory<byte> rgba, ReadOnlyMemory<byte> alternate, int width, int height, AvifEncodeOptions? options = null, AvifGainMapOptions? gainMap = null)
    {
        options ??= new();
        gainMap ??= new();
        Check(rgba.Length, alternate.Length, width, height, options, gainMap);
        DeviceTransfer.Upload(_stageIn.Ensure(rgba.Length), rgba.Span);
        DeviceTransfer.Upload(_stageSecond.Ensure(alternate.Length), alternate.Span);
        byte[] head = await CodeWithGainMapAsync(_stageIn.View, _stageSecond.View, width, height, options, gainMap);
        int length = await AssembleAsync(head, _stageOut.Ensure(head.Length + _codedLength));
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>
    /// Encode a picture and a second one for other displays, both held in JS typed arrays (browser accelerators only), as a file with a gain map; it comes back as a JS <see cref="Uint8Array"/>,
    /// which the caller disposes.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeWithGainMapAsync(TypedArray rgba, TypedArray alternate, int width, int height, AvifEncodeOptions? options = null, AvifGainMapOptions? gainMap = null)
    {
        ArgumentNullException.ThrowIfNull(rgba);
        ArgumentNullException.ThrowIfNull(alternate);
        options ??= new();
        gainMap ??= new();
        Check(rgba.ByteLength, alternate.ByteLength, width, height, options, gainMap);
        DeviceTransfer.Upload(_stageIn.Ensure(rgba.ByteLength), rgba);
        DeviceTransfer.Upload(_stageSecond.Ensure(alternate.ByteLength), alternate);
        byte[] head = await CodeWithGainMapAsync(_stageIn.View, _stageSecond.View, width, height, options, gainMap);
        int length = await AssembleAsync(head, _stageOut.Ensure(head.Length + _codedLength));
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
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

    /// <summary>Encode managed RGBA (straight alpha); returns the file (a terminal CPU sink; in a browser prefer the TypedArray overload).</summary>
    public Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, AvifEncodeOptions? options = null)
        => EncodeHostAsync(rgba, width, height, 1, false, options);

    /// <summary>Encode managed RGBA pictures (back to back) as an animated AVIF file.</summary>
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

    /// <summary>Encode RGBA held in a JS typed array (browser accelerators only); the file comes back as a JS <see cref="Uint8Array"/>, which the caller disposes.</summary>
    [SupportedOSPlatform("browser")]
    public Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, AvifEncodeOptions? options = null)
        => EncodeTypedAsync(rgba, width, height, 1, false, options);

    /// <summary>
    /// Encode RGBA pictures (back to back) held in a JS typed array as an animated AVIF file (browser accelerators only); returns the file as a JS <see cref="Uint8Array"/>,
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
        _stageSecond.Dispose();
        _maker?.Dispose();
        _stageOut.Dispose();
        _planes.Dispose();
        _unit.Dispose();
        _head.Dispose();
    }
}

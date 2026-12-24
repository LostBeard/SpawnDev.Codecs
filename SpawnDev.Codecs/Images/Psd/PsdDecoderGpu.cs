// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Photoshop files (PSD and PSB) on an ILGPU accelerator: the merged picture, every layer, and every stored channel (masks, saved selections, spot colours).
//
// API shape as everywhere here: three overloads per entry point.
//   - ArrayView1D : file already on the accelerator, pixels written into a caller-owned view.
//   - TypedArray  : browser. Of the file only its structure enters the .NET heap; the pixels are a JS Uint8Array.
//   - ReadOnlyMemory<byte> : managed.
// Only the part of a file that has the wanted samples goes to the accelerator: the merged picture of a file of 500 MB is its last piece.
//
// Read: versions 1 and 2 (large documents), 1, 8, 16 and 32 bits a sample, every colour mode, every compression (none, run lengths, zlib with and without prediction),
// layers in the ordinary place and in the blocks that 16 and 32-bit documents have them in.
//
// Conventions (checked against psd-tools and ffmpeg on 640 files, scripts/images/psd_reference.py):
//   * 32 bits a sample are linear light and get the sRGB curve; so does Lab (D50). ICC profiles are not applied (PsdMetadata has the profile): RGB is taken as sRGB,
//     CMYK as ink that takes away light, colour = (1 - C)(1 - K).
//   * The merged picture of a document with transparency lies on white. That is taken back: colour and alpha come out as from any other format.
//   * A document's channels beyond the colours are its transparency only if the file says so, else saved selections or spot colours.
//   * Layers come as they are stored: their own rectangle, without opacity, mask, effects or blending.
//   * Duotone and multichannel pictures are shown as the gray of their (first) channel.

using System.Buffers.Binary;
using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>Photoshop file decoder (PSD and PSB) running on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance. Pixels need an accelerator with scatter stores (all but WebGL); a file's facts can be read on every one.</remarks>
public sealed class PsdDecoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly PsdDecodeKernels _kernels;
    private readonly StageBuffer<byte> _stageIn, _stageOut, _bytes;
    private readonly StageBuffer<int> _job, _sums, _starts, _planes, _scratch, _status, _picks;
    private readonly bool _scatter;

    /// <summary>How large a picture may be. Files above it are refused with a <see cref="DecodeLimitException"/> before memory is taken for them; the facts about them stay readable.</summary>
    public DecodeLimits Limits { get; set; } = DecodeLimits.Default;

    /// <summary>A decoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public PsdDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new PsdDecodeKernels(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _bytes = new StageBuffer<byte>(accelerator);
        _job = new StageBuffer<int>(accelerator);
        _sums = new StageBuffer<int>(accelerator);
        _starts = new StageBuffer<int>(accelerator);
        _planes = new StageBuffer<int>(accelerator);
        _scratch = new StageBuffer<int>(accelerator);
        _status = new StageBuffer<int>(accelerator);
        _picks = new StageBuffer<int>(accelerator);
        _scatter = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true });
    }

    /// <summary>
    /// Compile and load every kernel the decoder uses, so the first decode does not wait for them. The loads start together
    /// (a browser builds their pipelines side by side) and yield to the browser's event loop before each compile.
    /// </summary>
    public Task WarmUpAsync()
    {
        RequireScatter();
        return _kernels.WarmUpAsync();
    }

    private void RequireScatter()
    {
        if (!_scatter) throw new NotSupportedException($"Decoding PSD needs scatter stores, which the {_accelerator.AcceleratorType} accelerator does not have.");
    }

    // ------------------------------------------------------------------
    // Where a file is
    // ------------------------------------------------------------------

    /// <summary>A file, wherever it lies.</summary>
    private abstract class Source
    {
        public abstract int Length { get; }
        public abstract Task<byte[]> ReadAsync(int at, int count);
        /// <summary>The big-endian 16-bit words at these positions.</summary>
        public abstract Task<int[]> WordsAsync(int[] at);
        /// <summary>The bytes from <paramref name="from"/> to <paramref name="to"/> on the accelerator: a view, and where in it byte 0 of the file would be.</summary>
        public abstract (ArrayView1D<byte, Stride1D.Dense> View, int Zero) Stage(int from, int to);
    }

    private sealed class ManagedSource(PsdDecoderGpu decoder, ReadOnlyMemory<byte> file) : Source
    {
        public override int Length => file.Length;
        public override Task<byte[]> ReadAsync(int at, int count) => Task.FromResult(file.Slice(at, count).ToArray());
        public override Task<int[]> WordsAsync(int[] at) => Task.FromResult(at.Select(p => (int)BinaryPrimitives.ReadUInt16BigEndian(file.Span.Slice(p))).ToArray());

        public override (ArrayView1D<byte, Stride1D.Dense> View, int Zero) Stage(int from, int to)
        {
            var view = decoder._stageIn.Ensure(Math.Max(4, to - from));
            DeviceTransfer.Upload(view, file.Span.Slice(from, to - from));
            return (view, -from);
        }
    }

    private sealed class DeviceSource(PsdDecoderGpu decoder, ArrayView1D<byte, Stride1D.Dense> file, int length) : Source
    {
        public override int Length => length;
        public override Task<byte[]> ReadAsync(int at, int count) => DeviceTransfer.DownloadAsync(file.SubView(at, count), count);

        public override async Task<int[]> WordsAsync(int[] at)
        {
            var view = decoder._picks.Ensure(at.Length).SubView(0, at.Length);
            view.CopyFromCPU(at);
            await decoder._kernels.PickAsync(file, view);
            await decoder._accelerator.SynchronizeAsync();
            return await view.CopyToHostAsync();
        }

        public override (ArrayView1D<byte, Stride1D.Dense> View, int Zero) Stage(int from, int to) => (file, 0);
    }

    [SupportedOSPlatform("browser")]
    private sealed class ScriptSource(PsdDecoderGpu decoder, Uint8Array file) : Source
    {
        private readonly int _length = checked((int)file.ByteLength);
        public override int Length => _length;

        public override Task<byte[]> ReadAsync(int at, int count)
        {
            using var part = file.SubArray(at, at + count);
            return Task.FromResult(part.ReadBytes());
        }

        public override Task<int[]> WordsAsync(int[] at)
        {
            var words = new int[at.Length];
            for (int i = 0; i < at.Length; i++)
            {
                using var part = file.SubArray(at[i], at[i] + 2);
                words[i] = BinaryPrimitives.ReadUInt16BigEndian(part.ReadBytes());
            }
            return Task.FromResult(words);
        }

        public override (ArrayView1D<byte, Stride1D.Dense> View, int Zero) Stage(int from, int to)
        {
            using var part = file.SubArray(from, to);
            var view = decoder._stageIn.Ensure(Math.Max(4, to - from));
            DeviceTransfer.Upload(view, part);
            return (view, -from);
        }
    }

    private static Task<PsdFile> OpenAsync(Source source) => PsdFile.ReadAsync(new PsdReader(source.Length, source.ReadAsync), source.WordsAsync);

    private ManagedSource From(ReadOnlyMemory<byte> file)
    {
        if (file.IsEmpty) throw new ArgumentException("File is empty.", nameof(file));
        return new ManagedSource(this, file);
    }

    private DeviceSource From(ArrayView1D<byte, Stride1D.Dense> file, int fileLength)
    {
        if (fileLength <= 0 || fileLength > file.Length) throw new ArgumentOutOfRangeException(nameof(fileLength));
        return new DeviceSource(this, file, fileLength);
    }

    [SupportedOSPlatform("browser")]
    private static Uint8Array BytesOf(TypedArray file)
    {
        ArgumentNullException.ThrowIfNull(file);
        using var buffer = file.Buffer;
        return new Uint8Array(buffer, file.ByteOffset, file.ByteLength);
    }

    // ------------------------------------------------------------------
    // The pipeline
    // ------------------------------------------------------------------

    /// <summary>One decode: what the kernels get told, and which bytes of the file they need.</summary>
    private sealed class Work
    {
        public readonly int[] Job = new int[PsdJob.Ints];
        public int Width, Height, RowBytes, Planes, Listed, Streams, Steps;
        public long Unzipped;
        public int From = int.MaxValue, To;
        public bool Unpacks, Real;

        public Work(PsdFile f, int width, int height)
        {
            (Width, Height, RowBytes) = (width, height, f.RowBytes(width));
            Real = f.Depth == 32 || f.Mode == PsdColorMode.Lab;
            Job[PsdJob.Width] = width;
            Job[PsdJob.Height] = height;
            Job[PsdJob.RowBytes] = RowBytes;
            Job[PsdJob.RowInts] = (RowBytes + 3) / 4;
            Job[PsdJob.Depth] = f.Depth;
            Job[PsdJob.LengthBytes] = f.Version == 1 ? 2 : 4;
            Job[PsdJob.Mode] = (int)f.Mode;
            Job[PsdJob.Alpha] = Job[PsdJob.Transparent] = -1;
            System.Array.Fill(Job, -1, PsdJob.Lists, PsdJob.MaxLists);
            if (f.Mode == PsdColorMode.Indexed)
                for (int i = 0; i < 256; i++) Job[PsdJob.Palette + i] = f.Table[i] | f.Table[256 + i] << 8 | f.Table[512 + i] << 16;
        }

        /// <summary>One more plane. <paramref name="data"/>, <paramref name="end"/>: its bytes, in the file or (zlib) in what comes out of the stream.</summary>
        public void Plane(PsdCompression compression, long data, long end, int firstRow, bool chained)
        {
            int d = PsdJob.Planes + Planes++ * PsdJob.PlaneInts;
            Job[d + PsdJob.Compression] = (int)compression;
            Job[d + PsdJob.Data] = (int)data;
            Job[d + PsdJob.End] = (int)end;
            Job[d + PsdJob.FirstRow] = firstRow;
            Job[d + PsdJob.Chained] = chained ? 1 : 0;
            Unpacks |= compression is PsdCompression.Raw or PsdCompression.Rle;
        }

        /// <summary>One more zlib stream; where its bytes will be.</summary>
        public long Stream(long at, long length, long size)
        {
            if (size > 1032 * length) throw PsdFile.Damaged(TooShort);   // (the most DEFLATE gives)
            long to = Unzipped;
            Unzipped += size + 3 & ~3L;
            if (Unzipped > int.MaxValue) throw PsdFile.Damaged("a zlib stream of more than 2 GB");
            int s = PsdJob.Streams + Streams++ * PsdJob.StreamInts;
            (Job[s], Job[s + 1], Job[s + 2], Job[s + 3]) = ((int)at, (int)length, (int)to, (int)size);
            Steps = Math.Max(Steps, InflateGpu.MaxSteps(length, size));
            return to;
        }

        /// <summary>The file's bytes from here to there are needed.</summary>
        public void Need(long from, long to)
        {
            From = (int)Math.Min(From, from);
            To = (int)Math.Max(To, to);
        }

        /// <summary>The first byte that goes to the accelerator is at <paramref name="zero"/> less than in the file.</summary>
        public void Move(int zero)
        {
            for (int p = 0; p < Planes; p++)
            {
                int d = PsdJob.Planes + p * PsdJob.PlaneInts;
                if ((PsdCompression)Job[d + PsdJob.Compression] is not (PsdCompression.Raw or PsdCompression.Rle)) continue;
                Job[d + PsdJob.Data] += zero;
                Job[d + PsdJob.End] += zero;
            }
            for (int i = 0; i < PsdJob.MaxLists; i++) if (Job[PsdJob.Lists + i] >= 0) Job[PsdJob.Lists + i] += zero;
            for (int s = 0; s < Streams; s++) Job[PsdJob.Streams + s * PsdJob.StreamInts] += zero;
        }
    }

    private const string TooShort = "a channel has less data than its size needs";

    /// <summary>Channels of the merged picture as planes, in ascending order.</summary>
    private static Work Merged(PsdFile f, int fileLength, IReadOnlyList<int> channels)
    {
        var w = new Work(f, f.Width, f.Height);
        long at = f.MergedAt, room = fileLength - at, size = (long)w.RowBytes * w.Height;
        int last = channels[channels.Count - 1];
        switch (f.Compression)
        {
            case PsdCompression.Raw:
                if (size * (last + 1) > room) throw PsdFile.Damaged(TooShort);
                foreach (int c in channels) w.Plane(PsdCompression.Raw, at + c * size, at + (c + 1) * size, 0, false);
                w.Need(at + channels[0] * size, at + (last + 1) * size);
                break;
            case PsdCompression.Rle:
                // one list for all channels, then all the rows
                long list = (long)w.Height * w.Job[PsdJob.LengthBytes];
                if (list * f.Channels > room) throw PsdFile.Damaged(TooShort);
                for (int c = 0; c <= last; c++) w.Job[PsdJob.Lists + c] = (int)(at + c * list);
                w.Listed = checked((last + 1) * w.Height);
                foreach (int c in channels) w.Plane(PsdCompression.Rle, at + f.Channels * list, fileLength, c * w.Height, true);
                w.Need(at, fileLength);
                break;
            default:
                if (f.Compression == PsdCompression.ZipPrediction && f.Depth == 1) throw PsdFile.Damaged("prediction for 1 bit a sample");
                long to = w.Stream(at, room, size * f.Channels);
                foreach (int c in channels) w.Plane(f.Compression, to + c * size, to + (c + 1) * size, 0, false);
                w.Need(at, fileLength);
                break;
        }
        return w;
    }

    /// <summary>Channels of a layer as planes; they all have the same rectangle.</summary>
    private static Work Of(PsdFile f, PsdLayerInfo layer, IReadOnlyList<int> ids)
    {
        var (width, height) = layer.SizeOf(ids[0]);
        var w = new Work(f, width, height);
        long size = (long)w.RowBytes * height;
        foreach (int id in ids)
        {
            var c = layer.Channels.First(x => x.Id == id && x.Length > 2);
            long at = c.At, end = at + c.Length - 2;
            int p = w.Planes;
            switch (c.Compression)
            {
                case PsdCompression.Raw:
                    if (end - at < size) throw PsdFile.Damaged(TooShort);
                    w.Plane(PsdCompression.Raw, at, end, 0, false);
                    break;
                case PsdCompression.Rle:
                    long list = (long)height * w.Job[PsdJob.LengthBytes];
                    if (end - at < list) throw PsdFile.Damaged(TooShort);
                    w.Job[PsdJob.Lists + p] = (int)at;
                    w.Listed = checked((p + 1) * height);
                    w.Plane(PsdCompression.Rle, at + list, end, p * height, false);
                    break;
                default:
                    if (c.Compression == PsdCompression.ZipPrediction && f.Depth == 1) throw PsdFile.Damaged("prediction for 1 bit a sample");
                    long to = w.Stream(at, end - at, size);
                    w.Plane(c.Compression!.Value, to, to + size, 0, false);
                    break;
            }
            w.Need(at, end);
        }
        return w;
    }

    /// <summary>The rows and ints of all planes; a picture above the limit is refused, and one whose numbers do not fit the kernels'.</summary>
    private (long Rows, long Ints) CheckSize(Work w, PixelFormat? format)
    {
        Limits.CheckPixels("PSD picture", w.Width, w.Height);
        long rows = (long)w.Planes * w.Height, ints = rows * w.Job[PsdJob.RowInts];
        if (rows >= int.MaxValue || ints > int.MaxValue || (long)w.Width * w.Height * (format == PixelFormat.Rgba16 ? 8 : 4) > int.MaxValue) throw PsdFile.Damaged($"a picture of {w.Width}x{w.Height} is too large");
        return (rows, ints);
    }

    /// <summary>Make the planes, then RGBA of them (<paramref name="format"/>) or, without a format, the first one's samples.</summary>
    private async Task RunAsync(Source source, Work w, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat? format)
    {
        RequireScatter();
        var (rows, ints) = CheckSize(w, format);
        var (file, zero) = source.Stage(w.From, w.To);
        w.Move(zero);
        w.Job[PsdJob.Wide] = format == PixelFormat.Rgba16 ? 1 : 0;

        var job = _job.Ensure(PsdJob.Ints);
        job.SubView(0, PsdJob.Ints).CopyFromCPU(w.Job);
        var status = _status.Ensure(PsdJob.StatusInts);
        status.SubView(0, PsdJob.StatusInts).MemSetToZero();
        var planes = _planes.Ensure(ints);
        if (w.Unpacks)
        {
            var (sums, starts) = PsdDecodeKernels.ListInts(w.Listed);
            await _kernels.UnpackAsync(file, job, _sums.Ensure(Math.Max(1, sums)), _starts.Ensure(starts), planes, status, w.Listed, (int)rows, w.RowBytes);
        }
        if (w.Streams > 0)
            await _kernels.UnzipAsync(file, _bytes.Ensure(w.Unzipped), job, _scratch.Ensure(w.Streams * InflateGpu.ScratchInts), planes, status, w.Streams, w.Steps, (int)rows, w.RowBytes);
        int pixels = w.Width * w.Height;
        if (format == null) await _kernels.SamplesAsync(planes, job, output, pixels);
        else await _kernels.ConvertAsync(planes, job, output, pixels, w.Real);
        await _accelerator.SynchronizeAsync();

        var found = await status.SubView(0, PsdJob.StatusInts).CopyToHostAsync();
        if (found[0] != 0) throw PsdFile.Damaged("a row's run lengths lie outside of its channel");
        for (int s = 0; s < w.Streams; s++)
        {
            int size = w.Job[PsdJob.Streams + s * PsdJob.StreamInts + 3];
            if (found[1 + s] < 0) throw PsdFile.Damaged($"a zlib stream is damaged ({(InflateError)(-found[1 + s])})");
            if (found[1 + s] != size) throw PsdFile.Damaged(TooShort);
        }
    }

    private static void RequireRoom(ArrayView1D<byte, Stride1D.Dense> output, long bytes, string what)
    {
        if (output.Length < bytes) throw new ArgumentException($"output must hold {bytes} bytes for {what}.", nameof(output));
    }

    /// <param name="output">Asked for when the file has been found to hold the picture.</param>
    private Task PictureAsync(Source source, PsdFile f, Func<ArrayView1D<byte, Stride1D.Dense>> output, PixelFormat format)
    {
        var channels = Enumerable.Range(0, f.Colours).ToList();
        if (f.Transparency >= 0) channels.Add(f.Transparency);
        var w = Merged(f, source.Length, channels);
        w.Job[PsdJob.Alpha] = f.Transparency >= 0 ? f.Colours : -1;
        w.Job[PsdJob.Matted] = f.Matted ? 1 : 0;
        w.Job[PsdJob.Transparent] = f.TransparentEntry;
        CheckSize(w, format);
        return RunAsync(source, w, output(), format);
    }

    private static PsdLayerInfo LayerOf(PsdFile f, int index)
    {
        if (index < 0 || index >= f.Layers.Count) throw new ArgumentOutOfRangeException(nameof(index), $"The file has {f.Layers.Count} layers.");
        return f.Layers[index];
    }

    private static ImageInfo InfoOf(PsdFile f, PsdLayerInfo layer) => new(ImageFormat.Psd, layer.Width, layer.Height, layer.HasAlpha, f.Depth);

    private Task LayerAsync(Source source, PsdFile f, PsdLayerInfo layer, Func<ArrayView1D<byte, Stride1D.Dense>> output, PixelFormat format)
    {
        if (!layer.HasPixels) throw new ImageDecodeException(ImageFormat.Psd, $"layer {layer.Index} (\"{layer.Name}\") has no pixels (PsdLayerInfo.HasPixels)");
        var ids = Enumerable.Range(0, f.Colours).ToList();
        if (layer.HasAlpha) ids.Add(-1);
        var w = Of(f, layer, ids);
        w.Job[PsdJob.Alpha] = layer.HasAlpha ? f.Colours : -1;
        CheckSize(w, format);
        return RunAsync(source, w, output(), format);
    }

    /// <summary>The planes of one channel, and its size.</summary>
    private static Work ChannelOf(PsdFile f, int fileLength, int layerIndex, int channel)
    {
        if (layerIndex == -1)
        {
            if (channel < 0 || channel >= f.Channels) throw new ArgumentOutOfRangeException(nameof(channel), $"The merged picture has {f.Channels} channels.");
            return Merged(f, fileLength, new[] { channel });
        }
        var layer = LayerOf(f, layerIndex);
        var (width, height) = layer.SizeOf(channel);
        if (width == 0 || height == 0 || !layer.Channels.Any(c => c.Id == channel && c.Length > 2))
            throw new ImageDecodeException(ImageFormat.Psd, $"layer {layerIndex} (\"{layer.Name}\") has no samples for channel {channel}");
        return Of(f, layer, new[] { channel });
    }

    // ------------------------------------------------------------------
    // ArrayView1D overloads
    // ------------------------------------------------------------------

    /// <summary>
    /// The facts every image format has, for a file on the accelerator: use them to size the output of
    /// <see cref="DecodeAsync(ArrayView1D{byte, Stride1D.Dense}, int, ArrayView1D{byte, Stride1D.Dense}, PixelFormat)"/>.
    /// </summary>
    public async Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => (await OpenAsync(From(file, fileLength))).Info;

    /// <summary>What a file on the accelerator is: colour mode, channels and all layers.</summary>
    public async Task<PsdFileInfo> ReadFileInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => (await OpenAsync(From(file, fileLength))).Facts;

    /// <summary>Colour profile, EXIF, XMP, resolution and all other resources of a file on the accelerator.</summary>
    public async Task<PsdMetadata> ReadMetadataAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength) => (await OpenAsync(From(file, fileLength))).Metadata;

    /// <summary>
    /// Decode the merged picture of a file on the accelerator into a caller-owned view: all layers as they looked when the file was saved. A file may be without it
    /// (<see cref="PsdFileInfo.HasMergedPicture"/>); then what the program put in its place comes out, mostly white.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="output">Receives the tightly packed pixels; at least <see cref="ImageInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <returns>The facts about the picture.</returns>
    /// <exception cref="ImageDecodeException">The file is damaged.</exception>
    public async Task<ImageInfo> DecodeAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var source = From(file, fileLength);
        var f = await OpenAsync(source);
        RequireRoom(output, f.Info.GetPixelBufferSize(format), $"{f.Width}x{f.Height} {format}");
        await PictureAsync(source, f, () => output, format);
        return f.Info;
    }

    /// <summary>
    /// Decode a layer of a file on the accelerator into a caller-owned view: the pixels of its own rectangle, without its opacity, mask, effects or blend mode.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="index">The layer's place in <see cref="PsdFileInfo.Layers"/>.</param>
    /// <param name="output">Receives the tightly packed pixels; at least <see cref="PsdLayerInfo.GetPixelBufferSize"/> bytes.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <exception cref="ImageDecodeException">The file is damaged, or the layer has no pixels (<see cref="PsdLayerInfo.HasPixels"/>).</exception>
    public async Task<PsdLayerInfo> DecodeLayerAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int index, ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8)
    {
        var source = From(file, fileLength);
        var f = await OpenAsync(source);
        var layer = LayerOf(f, index);
        RequireRoom(output, layer.GetPixelBufferSize(format), $"{layer.Width}x{layer.Height} {format}");
        await LayerAsync(source, f, layer, () => output, format);
        return layer;
    }

    /// <summary>
    /// Decode the layers of a file on the accelerator one after the other, lowest first: <paramref name="onLayer"/> is awaited for each one that has pixels and that
    /// <paramref name="want"/> accepts (null: all), while <paramref name="output"/> holds the pixels of its rectangle.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="output">Holds one layer at a time: at least <see cref="PsdFileInfo.GetLargestLayerSize"/> bytes (or that of the largest wanted layer).</param>
    /// <param name="onLayer">Reads the pixels (copies them, queues kernels on them) and does not call this decoder.</param>
    /// <param name="want">Which layers are wanted.</param>
    /// <param name="format">Pixel layout to produce.</param>
    /// <param name="cancellationToken">Checked before each layer.</param>
    public async Task<PsdFileInfo> DecodeLayersAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, ArrayView1D<byte, Stride1D.Dense> output, Func<PsdLayerInfo, Task> onLayer,
        Func<PsdLayerInfo, bool>? want = null, PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onLayer);
        var source = From(file, fileLength);
        var f = await OpenAsync(source);
        foreach (var layer in Wanted(f, want))
        {
            cancellationToken.ThrowIfCancellationRequested();
            RequireRoom(output, layer.GetPixelBufferSize(format), $"{layer.Width}x{layer.Height} {format}");
            await LayerAsync(source, f, layer, () => output, format);
            await onLayer(layer);
        }
        return f.Facts;
    }

    /// <summary>
    /// The samples of one stored channel of a file on the accelerator, as they are: a mask, a saved selection, a spot colour, or a colour without conversion.
    /// </summary>
    /// <param name="file">The file's bytes (may be longer than <paramref name="fileLength"/>).</param>
    /// <param name="fileLength">Number of valid bytes in <paramref name="file"/>.</param>
    /// <param name="layerIndex">A layer; -1: the merged picture.</param>
    /// <param name="channel">For a layer <see cref="PsdChannelInfo.Id"/>, for the merged picture 0 to <see cref="PsdFileInfo.ChannelCount"/> - 1.</param>
    /// <param name="output">Receives the samples without gaps, <see cref="PsdFileInfo.BytesPerSample"/> each, little endian.</param>
    /// <returns>Width and height of the channel's rectangle (a mask has its own, <see cref="PsdLayerInfo.Mask"/>).</returns>
    public async Task<(int Width, int Height)> DecodeChannelAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int layerIndex, int channel, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var source = From(file, fileLength);
        var f = await OpenAsync(source);
        var w = ChannelOf(f, fileLength, layerIndex, channel);
        RequireRoom(output, (long)w.Width * w.Height * f.Facts.BytesPerSample, $"{w.Width}x{w.Height} samples");
        await RunAsync(source, w, output, null);
        return (w.Width, w.Height);
    }

    private static IEnumerable<PsdLayerInfo> Wanted(PsdFile f, Func<PsdLayerInfo, bool>? want) => f.Layers.Where(l => l.HasPixels && (want == null || want(l)));

    // ------------------------------------------------------------------
    // Managed overloads
    // ------------------------------------------------------------------

    /// <summary>The facts every image format has, for a managed file.</summary>
    public async Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file) => (await OpenAsync(From(file))).Info;

    /// <summary>What a managed file is: colour mode, channels and all layers.</summary>
    public async Task<PsdFileInfo> ReadFileInfoAsync(ReadOnlyMemory<byte> file) => (await OpenAsync(From(file))).Facts;

    /// <summary>Colour profile, EXIF, XMP, resolution and all other resources of a managed file.</summary>
    public async Task<PsdMetadata> ReadMetadataAsync(ReadOnlyMemory<byte> file) => (await OpenAsync(From(file))).Metadata;

    /// <summary>
    /// Decode the merged picture of a managed file; the pixels come back as a managed array (in a browser prefer the <see cref="TypedArray"/> overload). A file may be
    /// without it (<see cref="PsdFileInfo.HasMergedPicture"/>); then what the program put in its place comes out, mostly white.
    /// </summary>
    public async Task<DecodedImage> DecodeAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8)
    {
        var source = From(file);
        var f = await OpenAsync(source);
        long bytes = f.Info.GetPixelBufferSize(format);
        await PictureAsync(source, f, () => _stageOut.Ensure(bytes), format);
        return new DecodedImage(f.Info, await DeviceTransfer.DownloadAsync(_stageOut.View, bytes), format);
    }

    /// <summary>Decode layer <paramref name="index"/> of a managed file: the pixels of its own rectangle, without its opacity, mask, effects or blend mode.</summary>
    /// <exception cref="ImageDecodeException">The file is damaged, or the layer has no pixels (<see cref="PsdLayerInfo.HasPixels"/>).</exception>
    public async Task<DecodedImage> DecodeLayerAsync(ReadOnlyMemory<byte> file, int index, PixelFormat format = PixelFormat.Rgba8)
    {
        var source = From(file);
        var f = await OpenAsync(source);
        return await ManagedLayerAsync(source, f, LayerOf(f, index), format);
    }

    private async Task<DecodedImage> ManagedLayerAsync(Source source, PsdFile f, PsdLayerInfo layer, PixelFormat format)
    {
        long bytes = layer.GetPixelBufferSize(format);
        await LayerAsync(source, f, layer, () => _stageOut.Ensure(Math.Max(4, bytes)), format);
        return new DecodedImage(InfoOf(f, layer), await DeviceTransfer.DownloadAsync(_stageOut.View, bytes), format);
    }

    /// <summary>
    /// Decode the layers of a managed file one after the other, lowest first: <paramref name="onLayer"/> is awaited for each one that has pixels and that
    /// <paramref name="want"/> accepts (null: all).
    /// </summary>
    public async Task<PsdFileInfo> DecodeLayersAsync(ReadOnlyMemory<byte> file, Func<PsdLayerInfo, DecodedImage, Task> onLayer, Func<PsdLayerInfo, bool>? want = null,
        PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onLayer);
        var source = From(file);
        var f = await OpenAsync(source);
        foreach (var layer in Wanted(f, want))
        {
            cancellationToken.ThrowIfCancellationRequested();
            await onLayer(layer, await ManagedLayerAsync(source, f, layer, format));
        }
        return f.Facts;
    }

    /// <summary>
    /// The samples of one stored channel of a managed file, as they are: a mask, a saved selection, a spot colour, or a colour without conversion.
    /// </summary>
    /// <param name="file">The file.</param>
    /// <param name="layerIndex">A layer; -1: the merged picture.</param>
    /// <param name="channel">For a layer <see cref="PsdChannelInfo.Id"/>, for the merged picture 0 to <see cref="PsdFileInfo.ChannelCount"/> - 1.</param>
    public async Task<PsdChannel> DecodeChannelAsync(ReadOnlyMemory<byte> file, int layerIndex, int channel)
    {
        var source = From(file);
        var f = await OpenAsync(source);
        var w = ChannelOf(f, file.Length, layerIndex, channel);
        int each = f.Facts.BytesPerSample;
        long bytes = (long)w.Width * w.Height * each;
        CheckSize(w, null);
        await RunAsync(source, w, _stageOut.Ensure(Math.Max(4, bytes)), null);
        return new PsdChannel(w.Width, w.Height, each, await DeviceTransfer.DownloadAsync(_stageOut.View, bytes));
    }

    // ------------------------------------------------------------------
    // TypedArray overloads (browser: the bulk of the bytes stays in JS)
    // ------------------------------------------------------------------

    /// <summary>The facts every image format has, for a file in a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<ImageInfo> ReadInfoAsync(TypedArray file)
    {
        using var bytes = BytesOf(file);
        return (await OpenAsync(new ScriptSource(this, bytes))).Info;
    }

    /// <summary>What a file in a JS typed array is: colour mode, channels and all layers.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<PsdFileInfo> ReadFileInfoAsync(TypedArray file)
    {
        using var bytes = BytesOf(file);
        return (await OpenAsync(new ScriptSource(this, bytes))).Facts;
    }

    /// <summary>Colour profile, EXIF, XMP, resolution and all other resources of a file in a JS typed array.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<PsdMetadata> ReadMetadataAsync(TypedArray file)
    {
        using var bytes = BytesOf(file);
        return (await OpenAsync(new ScriptSource(this, bytes))).Metadata;
    }

    /// <summary>
    /// Decode the merged picture of a file in a JS typed array (browser accelerators only). The pixels come back as a JS <see cref="Uint8Array"/> and never enter the
    /// .NET heap. The caller disposes the result.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8)
    {
        using var bytes = BytesOf(file);
        var source = new ScriptSource(this, bytes);
        var f = await OpenAsync(source);
        long size = f.Info.GetPixelBufferSize(format);
        await PictureAsync(source, f, () => _stageOut.Ensure(size), format);
        return new DecodedImageJS(f.Info, await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size), format);
    }

    /// <summary>Decode layer <paramref name="index"/> of a file in a JS typed array (browser accelerators only): the pixels of its own rectangle. The caller disposes the result.</summary>
    /// <exception cref="ImageDecodeException">The file is damaged, or the layer has no pixels (<see cref="PsdLayerInfo.HasPixels"/>).</exception>
    [SupportedOSPlatform("browser")]
    public async Task<DecodedImageJS> DecodeLayerAsync(TypedArray file, int index, PixelFormat format = PixelFormat.Rgba8)
    {
        using var bytes = BytesOf(file);
        var source = new ScriptSource(this, bytes);
        var f = await OpenAsync(source);
        return await ScriptLayerAsync(source, f, LayerOf(f, index), format);
    }

    [SupportedOSPlatform("browser")]
    private async Task<DecodedImageJS> ScriptLayerAsync(Source source, PsdFile f, PsdLayerInfo layer, PixelFormat format)
    {
        long size = layer.GetPixelBufferSize(format);
        await LayerAsync(source, f, layer, () => _stageOut.Ensure(Math.Max(4, size)), format);
        return new DecodedImageJS(InfoOf(f, layer), await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, size), format);
    }

    /// <summary>
    /// Decode the layers of a file in a JS typed array one after the other, lowest first (browser accelerators only): <paramref name="onLayer"/> is awaited for each one
    /// that has pixels and that <paramref name="want"/> accepts (null: all), and disposes the picture it gets.
    /// </summary>
    [SupportedOSPlatform("browser")]
    public async Task<PsdFileInfo> DecodeLayersAsync(TypedArray file, Func<PsdLayerInfo, DecodedImageJS, Task> onLayer, Func<PsdLayerInfo, bool>? want = null,
        PixelFormat format = PixelFormat.Rgba8, CancellationToken cancellationToken = default)
    {
        ArgumentNullException.ThrowIfNull(onLayer);
        using var bytes = BytesOf(file);
        var source = new ScriptSource(this, bytes);
        var f = await OpenAsync(source);
        foreach (var layer in Wanted(f, want))
        {
            cancellationToken.ThrowIfCancellationRequested();
            await onLayer(layer, await ScriptLayerAsync(source, f, layer, format));
        }
        return f.Facts;
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _stageIn.Dispose();
        _stageOut.Dispose();
        _bytes.Dispose();
        _job.Dispose();
        _sums.Dispose();
        _starts.Dispose();
        _planes.Dispose();
        _scratch.Dispose();
        _status.Dispose();
        _picks.Dispose();
    }
}

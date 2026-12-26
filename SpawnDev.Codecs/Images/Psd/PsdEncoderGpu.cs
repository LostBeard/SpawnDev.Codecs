// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Layered PSD and PSB writer (Photoshop file format, versions 1 and 2), accelerator-resident: every pixel byte of the file is written by kernels
// (PsdKernels: gather, pack, lay out, emit). The host is a coordinator: it checks the document, uploads managed pixels (a terminal upload of caller
// data), computes the positions of the parts from the sizes the kernels report, and builds the file's METADATA (header, resources, the layer records
// with their names, rectangles and blend keys: PsdEncoderGpu.Layout.cs), which is the caller's data, not codec data.
//
// File: header | color mode data | image resources | layer and mask info | merged image. A layer's channels are its transparency (-1), its colours
// (0, 1 ...) and its masks (-2, -3), each with a compression word of its own; the merged image has one for all its channels: colours, transparency,
// saved selections and spot colours. Layers of 16 and 32 bits are in a block of their own (Lr16, Lr32), as Photoshop writes them. A layer keeps its
// full rectangle: negative coordinates and pixels past the canvas are stored as given. Not supported (scatter): WebGL.
//
// The channels are coded in batches, in the file's order: the planes' bytes are laid out, packed, their sizes come back, the host puts them one behind
// the other, and the kernels write them there. A batch is as many planes as fit in GatherBudget; a plane that is larger is one alone.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Compression;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Images.Psd;

/// <summary>Writes a layered PSD or PSB on an ILGPU accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight call per instance.</remarks>
public sealed partial class PsdEncoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly PsdKernels _kernels;
    private readonly DeflateBlockRunner _deflate;
    private readonly StageBuffer<byte> _stageIn, _stageOut, _bytes;
    private readonly StageBuffer<int> _jobs, _planes, _rowLengths, _rowOffsets, _sums, _totals, _words, _streams, _blockAt;

    /// <summary>An encoder bound to <paramref name="accelerator"/>. Compiles no kernels (see <see cref="WarmUpAsync"/>).</summary>
    public PsdEncoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new PsdKernels(accelerator);
        _deflate = new DeflateBlockRunner(accelerator, ZlibCompressorGpu.DefaultBlockSize, 0);
        _stageIn = new StageBuffer<byte>(accelerator);
        _stageOut = new StageBuffer<byte>(accelerator);
        _bytes = new StageBuffer<byte>(accelerator);
        _jobs = new StageBuffer<int>(accelerator);
        _planes = new StageBuffer<int>(accelerator);
        _rowLengths = new StageBuffer<int>(accelerator);
        _rowOffsets = new StageBuffer<int>(accelerator);
        _sums = new StageBuffer<int>(accelerator);
        _totals = new StageBuffer<int>(accelerator);
        _words = new StageBuffer<int>(accelerator);
        _streams = new StageBuffer<int>(accelerator);
        _blockAt = new StageBuffer<int>(accelerator);
        bool browser = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;
        GatherBudget = browser ? 64 << 20 : 256 << 20;
    }

    /// <summary>Compile and load the kernels, so the first encode does not wait for them: those for documents of 8 bits, and with
    /// <paramref name="everyCompression"/> also those for channels that are not compressed or by zlib (16 and 32 bits need them).</summary>
    public Task WarmUpAsync(bool everyCompression = false) => LoadAsync(true, everyCompression, everyCompression);

    private Task LoadAsync(bool rle, bool raw, bool zip)
    {
        var loads = new List<Func<Task>> { _kernels.LoadCommonAsync };
        if (rle) loads.Add(_kernels.LoadRleAsync);
        if (raw) loads.Add(_kernels.LoadRawAsync);
        if (zip)
        {
            loads.Add(_kernels.LoadZipAsync);
            loads.Add(_deflate.Kernels.EnsureKernelsAsync);
        }
        return KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
    }

    /// <summary>Bytes of planes that one batch lays out at most, unless a plane alone is larger. Tests make it small; the file does not depend on it.</summary>
    internal long GatherBudget { get; set; }

    /// <summary>Bytes that one launch lays out, packs or copies at most, unless a row alone is larger.</summary>
    internal const int BytesPerLaunch = 1 << 23;

    /// <summary>Blocks that one launch copies.</summary>
    private const int BlocksPerLaunch = 256;

    /// <summary>Upper bound on the encoded size. Throws <see cref="ArgumentException"/> on an invalid document.</summary>
    public static int GetMaxEncodedSize(PsdDocument document)
    {
        var shape = Describe(document);
        var lengths = new long[shape.Slots];
        long merged = 0;
        foreach (var s in shape.Sources)
        {
            long most = shape.MaxPlane(s);
            for (int p = 0; p < s.Planes; p++)
                if (s.Slot >= 0) lengths[s.Slot + p] = most;
                else merged += most;
        }
        // (one stream for all of the merged picture ends no later than one for each of its planes)
        var (head, tail) = BuildMetadata(document, shape, lengths);
        return Checked(head.LongLength + shape.ChannelBytes(lengths) + tail.Length + merged, "The file at its largest");
    }

    // ------------------------------------------------------------------ encode

    /// <summary>Some planes of a source that are coded in one batch.</summary>
    private sealed record Run(Source Source, int First, int Count);

    /// <summary>
    /// Write <paramref name="document"/> into <paramref name="output"/> (layers and composite as accelerator views or managed bytes, see
    /// <see cref="PsdLayer"/>; managed pixels are uploaded). Returns the file length. <see cref="GetMaxEncodedSize"/> bytes are always enough.
    /// </summary>
    /// <exception cref="ArgumentException">The document is invalid, or the output is smaller than the file (what is in it then is of no use).</exception>
    public async Task<int> EncodeAsync(PsdDocument document, ArrayView1D<byte, Stride1D.Dense> output)
    {
        var shape = Describe(document);
        var used = shape.Sources.Select(s => shape.CompressionOf(s)).Distinct().ToList();
        await LoadAsync(used.Contains(PsdCompression.Rle), used.Contains(PsdCompression.Raw), used.Any(IsZip));

        // the bytes before the channels do not get longer or shorter with them
        var lengths = new long[shape.Slots];
        long at = BuildMetadata(document, shape, lengths).Head.LongLength;
        var place = new Placer(shape, lengths, at, output.Length);
        Source? held = null;
        foreach (var batch in Batches(shape, shape.Sources.Where(s => s.Slot >= 0))) held = await CodeAsync(shape, batch, output, place, held);

        var (head, tail) = BuildMetadata(document, shape, lengths);
        long tailAt = head.LongLength + shape.ChannelBytes(lengths);
        place.StartMerged(tailAt + tail.Length);
        foreach (var batch in Batches(shape, shape.Sources.Where(s => s.Slot < 0))) held = await CodeAsync(shape, batch, output, place, held);

        // the metadata, and the compression word of every channel of a layer
        int total = place.Need(place.At);
        DeviceTransfer.Upload(output.SubView(0, head.Length), head);
        DeviceTransfer.Upload(output.SubView((int)tailAt, tail.Length), tail);
        var words = shape.Words(lengths, head.LongLength);
        if (words.Length > 0)
        {
            _words.Ensure(words.Length);
            _words.View.SubView(0, words.Length).CopyFromCPU(words);
            _kernels.Words(words.Length / 2, _words.View, output);
        }
        await _accelerator.SynchronizeAsync();
        return total;
    }

    private static bool IsZip(PsdCompression c) => c is PsdCompression.Zip or PsdCompression.ZipPrediction;

    /// <summary>The sources' planes in the file's order, cut into batches of one compression each. A merged picture in one zlib stream is one batch.</summary>
    private IEnumerable<List<Run>> Batches(Shape shape, IEnumerable<Source> sources)
    {
        var batch = new List<Run>();
        long bytes = 0;
        foreach (var s in sources)
        {
            var c = shape.CompressionOf(s);
            long plane = Spaced(s, c, s.Slot < 0);
            if (s.Slot < 0 && IsZip(c))
            {
                batch.Add(new Run(s, 0, s.Planes));
                continue;
            }
            if (batch.Count > 0 && bytes + plane * s.Planes > GatherBudget)
            {
                yield return batch;
                batch = new List<Run>();
                bytes = 0;
            }
            if (plane * s.Planes <= GatherBudget)
            {
                batch.Add(new Run(s, 0, s.Planes));
                bytes += plane * s.Planes;
                continue;
            }
            // larger than a batch: some of its planes at a time
            int per = (int)Math.Max(1, GatherBudget / plane);
            for (int first = 0; first < s.Planes; first += per) yield return new List<Run> { new(s, first, Math.Min(per, s.Planes - first)) };
        }
        if (batch.Count > 0) yield return batch;
    }

    /// <summary>From the beginning of a plane to that of the next one: streams of their own begin with a block of the compressor.</summary>
    private long Spaced(Source s, PsdCompression c, bool merged) => IsZip(c) && !merged ? Align(s.PlaneBytes, _deflate.BlockSize) : s.PlaneBytes;

    private static long Align(long value, long to) => (value + to - 1) / to * to;

    /// <summary>Codes one batch into <paramref name="output"/>. Returns the source whose pixels are uploaded, when it is the only one; <paramref name="held"/> is that of the batch before.</summary>
    private async Task<Source?> CodeAsync(Shape shape, List<Run> batch, ArrayView1D<byte, Stride1D.Dense> output, Placer place, Source? held)
    {
        var compression = shape.CompressionOf(batch[0].Source);
        bool zip = IsZip(compression), merged = batch[0].Source.Slot < 0;
        var pacer = new LaunchPacer(_accelerator);
        held = Stage(batch, held);

        // ---- the planes' bytes ----
        var jobs = new int[batch.Count * PsdWrite.JobInts];
        var planes = new List<(Source Source, int Plane, int From)>();
        long end = 0;
        for (int r = 0; r < batch.Count; r++)
        {
            var (s, first, count) = batch[r];
            long stride = Spaced(s, compression, merged);
            int from = Checked(end, "The planes of the merged picture"), j = r * PsdWrite.JobInts;
            jobs[j + PsdWrite.Width] = s.Width;
            jobs[j + PsdWrite.Components] = s.Components;
            jobs[j + PsdWrite.SampleBytes] = shape.SampleBytes;
            jobs[j + PsdWrite.Bits] = shape.Depth;
            jobs[j + PsdWrite.RowBytes] = s.RowBytes;
            jobs[j + PsdWrite.Rows] = s.Height;
            jobs[j + PsdWrite.Rotate] = s.Rotate;
            jobs[j + PsdWrite.Alpha] = s.Matte;
            jobs[j + PsdWrite.Predict] = compression == PsdCompression.ZipPrediction ? 1 : 0;
            jobs[j + PsdWrite.At] = from;
            jobs[j + PsdWrite.Stride] = (int)stride;
            jobs[j + PsdWrite.First] = first;
            for (int p = 0; p < count; p++) planes.Add((s, first + p, Checked(end + p * stride, "The planes of the merged picture")));
            end += count * stride;
        }
        var bytes = _bytes.Ensure(Checked(end, "The planes of the merged picture"));
        _jobs.Ensure(jobs.Length);
        _jobs.View.SubView(0, jobs.Length).CopyFromCPU(jobs);
        for (int r = 0; r < batch.Count; r++)
        {
            int size = (int)(batch[r].Source.PlaneBytes * batch[r].Count);
            for (int first = 0; first < size; first += BytesPerLaunch)
            {
                _kernels.Gather(Math.Min(BytesPerLaunch, size - first), batch[r].Source.View, bytes, _jobs.View, r, first);
                await pacer.LaunchedAsync();
            }
        }

        if (zip) await ZipAsync(shape, planes, (int)end, merged, output, place, pacer);
        else await RowsAsync(shape, compression == PsdCompression.Rle, planes, output, place, pacer);
        await _accelerator.SynchronizeAsync();
        return held;
    }

    /// <summary>Raw or run lengths, by rows.</summary>
    private async Task RowsAsync(Shape shape, bool rle, List<(Source Source, int Plane, int From)> planes, ArrayView1D<byte, Stride1D.Dense> output, Placer place, LaunchPacer pacer)
    {
        int count = planes.Count, rows = 0, chunks = 0;
        var info = new int[count * PsdWrite.PlaneInts];
        for (int p = 0; p < count; p++)
        {
            int d = p * PsdWrite.PlaneInts;
            info[d + PsdWrite.From] = planes[p].From;
            info[d + PsdWrite.PlaneRowBytes] = planes[p].Source.RowBytes;
            info[d + PsdWrite.PlaneRows] = planes[p].Source.Height;
            info[d + PsdWrite.RowStart] = rows;
            info[d + PsdWrite.ChunkStart] = chunks;
            rows = checked(rows + planes[p].Source.Height);
            chunks += (planes[p].Source.Height + PsdWrite.Chunk - 1) / PsdWrite.Chunk;
        }
        var ranges = RowRanges(planes);
        var view = _planes.Ensure(info.Length);
        int[]? packed = null;
        if (rle)
        {
            view.SubView(0, info.Length).CopyFromCPU(info);
            _rowLengths.Ensure(rows);
            _rowOffsets.Ensure(rows);
            _sums.Ensure(chunks);
            _totals.Ensure(count);
            foreach (var (first, n) in ranges)
            {
                _kernels.CountRows(n, _bytes.View, view, _rowLengths.View, count, first);
                await pacer.LaunchedAsync();
            }
            _kernels.ChunkSums(chunks, view, _rowLengths.View, _sums.View, count);
            _kernels.Prefix(count, view, _sums.View, _totals.View);
            await _accelerator.SynchronizeAsync();
            packed = await _totals.View.SubView(0, count).CopyToHostAsync();
        }
        for (int p = 0; p < count; p++)
        {
            var s = planes[p].Source;
            var (table, data) = place.Take(s, planes[p].Plane, rle ? (long)shape.RowEntry * s.Height : 0, packed != null ? packed[p] : s.PlaneBytes);
            info[p * PsdWrite.PlaneInts + PsdWrite.TableAt] = table;
            info[p * PsdWrite.PlaneInts + PsdWrite.DataAt] = data;
        }
        // (nothing is queued that reads the list: raw has not launched with it, run lengths have waited)
        view.SubView(0, info.Length).CopyFromCPU(info);
        if (rle)
        {
            _kernels.RowTable(chunks, view, _rowLengths.View, _sums.View, _rowOffsets.View, output, count, shape.RowEntry);
            await pacer.LaunchedAsync();
        }
        foreach (var (first, n) in ranges)
        {
            if (rle) _kernels.EmitRows(n, _bytes.View, view, _rowOffsets.View, output, count, first);
            else _kernels.CopyRows(n, _bytes.View, view, output, count, first);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>The rows of all planes, cut so that no launch has more than <see cref="BytesPerLaunch"/> (or one row).</summary>
    private static List<(int First, int Count)> RowRanges(List<(Source Source, int Plane, int From)> planes)
    {
        var ranges = new List<(int, int)>();
        int first = 0, row = 0;
        long bytes = 0;
        foreach (var (s, _, _) in planes)
        {
            int left = s.Height;
            while (left > 0)
            {
                int take = (int)Math.Min(left, (BytesPerLaunch - bytes) / s.RowBytes);
                if (take == 0 && row == first) take = 1;
                row += take;
                left -= take;
                bytes += (long)take * s.RowBytes;
                if (left == 0) continue;
                ranges.Add((first, row - first));
                first = row;
                bytes = 0;
            }
        }
        if (row > first) ranges.Add((first, row - first));
        return ranges;
    }

    /// <summary>zlib: one stream for each plane of a layer, or one for the whole merged picture.</summary>
    private async Task ZipAsync(Shape shape, List<(Source Source, int Plane, int From)> planes, int end, bool merged, ArrayView1D<byte, Stride1D.Dense> output, Placer place, LaunchPacer pacer)
    {
        int size = _deflate.BlockSize;
        var pieces = merged ? new List<(int From, int Length)> { (0, end) } : planes.Select(p => (p.From, Length: (int)p.Source.PlaneBytes)).ToList();
        var streams = new int[pieces.Count * PsdWrite.StreamInts];
        var table = new List<int>();
        for (int s = 0; s < pieces.Count; s++)
        {
            int blocks = DeflateBlockRunner.BlocksFor(pieces[s].Length, size);
            if (pieces[s].From != (long)table.Count * size) throw new InvalidOperationException("The streams' blocks are not one behind the other (internal error).");
            streams[s * PsdWrite.StreamInts + PsdWrite.BlockStart] = table.Count;
            streams[s * PsdWrite.StreamInts + PsdWrite.Blocks] = blocks;
            for (int b = 0; b < blocks; b++) table.Add(DeflateKernels.BlockEntry(Math.Min(size, pieces[s].Length - b * size), b == blocks - 1));
        }
        await _deflate.RunStreamsAsync(_bytes.View, table.ToArray(), shape.Level);
        var view = _streams.Ensure(streams.Length);
        view.SubView(0, streams.Length).CopyFromCPU(streams);
        _totals.Ensure(pieces.Count);
        _blockAt.Ensure(table.Count);
        _kernels.StreamTotals(pieces.Count, view, _deflate.Res, _totals.View);
        await _accelerator.SynchronizeAsync();
        int[] totals = await _totals.View.SubView(0, pieces.Count).CopyToHostAsync();
        for (int s = 0; s < pieces.Count; s++)
        {
            if (totals[s] < 0) throw new InvalidOperationException("zlib compression overflowed a block slot (internal error).");
            streams[s * PsdWrite.StreamInts + PsdWrite.StreamAt] = place.Take(planes[s].Source, planes[s].Plane, 0, totals[s]).Data;
        }
        view.SubView(0, streams.Length).CopyFromCPU(streams);
        _kernels.StreamLayout(pieces.Count, view, _deflate.Res, _blockAt.View, output);
        for (int first = 0; first < table.Count; first += BlocksPerLaunch)
        {
            _kernels.CopyBlocks(Math.Min(BlocksPerLaunch, table.Count - first), _deflate.Slots, _deflate.Res, _blockAt.View, output, _deflate.SlotCapacity, first);
            await pacer.LaunchedAsync();
        }
    }

    /// <summary>Pixels on the accelerator: the caller's views, or the managed bytes of the batch uploaded.</summary>
    private Source? Stage(List<Run> batch, Source? held)
    {
        var sources = batch.Select(r => r.Source).Distinct().ToList();
        if (sources.Count == 1 && ReferenceEquals(sources[0], held)) return held;
        long length = 0;
        var places = new long[sources.Count];
        for (int i = 0; i < sources.Count; i++)
        {
            if (sources[i].Device != null) continue;
            places[i] = Align(length, 256);     // (where the browser's GPU lets a view begin)
            length = places[i] + sources[i].InputBytes;
        }
        if (length > int.MaxValue) throw new ArgumentException("The managed pixels of a batch are larger than 2 GB; pass accelerator views.");
        if (length > 0) _stageIn.Ensure(length);
        for (int i = 0; i < sources.Count; i++)
        {
            var s = sources[i];
            if (s.Device is { } device)
            {
                s.View = device.SubView(0, s.InputBytes);
                continue;
            }
            var view = _stageIn.View.SubView(places[i], s.InputBytes);
            DeviceTransfer.Upload(view, s.Managed.Span.Slice(0, (int)s.InputBytes));
            s.View = view;
        }
        return sources.Count == 1 ? sources[0] : null;
    }

    /// <summary>Puts the coded planes one behind the other.</summary>
    private sealed class Placer(Shape shape, long[] lengths, long at, long room)
    {
        private int _next;          // the next entry of the shape's list of channels
        private long _table;        // where the next list of row lengths of the merged picture goes

        /// <summary>Where the next data go; at last the length of the file.</summary>
        public long At { get; private set; } = at;

        /// <summary>A position as an int, if the output is that long.</summary>
        public int Need(long end)
        {
            int length = Checked(end, "The file");
            if (length > room) throw new ArgumentException($"output must hold at least {end} bytes; it holds {room}. GetMaxEncodedSize is always enough.", "output");
            return length;
        }

        /// <summary>The merged picture's data begin here, behind the compression word: with run lengths first the lists of all planes.</summary>
        public void StartMerged(long start)
        {
            _table = start;
            At = start;
            if (shape.MergedCompression == PsdCompression.Rle) At += shape.Sources.Where(s => s.Slot < 0).Sum(s => (long)shape.RowEntry * s.Height * s.Planes);
        }

        /// <summary>The places of the list of row lengths and of the data of a plane.</summary>
        public (int Table, int Data) Take(Source source, int plane, long tableBytes, long dataBytes)
        {
            long table, data;
            if (source.Slot < 0)
            {
                table = _table;
                data = At;
                _table += tableBytes;
                At += dataBytes;
            }
            else
            {
                int slot = source.Slot + plane;
                // channels without data in between have their compression word only
                for (; shape.FileChannels[_next] != slot; _next++) At += 2;
                _next++;
                table = At + 2;
                data = table + tableBytes;
                lengths[slot] = tableBytes + dataBytes;
                At = data + dataBytes;
            }
            Need(At);
            return ((int)table, (int)data);
        }
    }

    /// <summary>Write <paramref name="document"/> and return the file as a managed array (a terminal CPU sink).</summary>
    public async Task<byte[]> EncodeAsync(PsdDocument document)
    {
        int max = GetMaxEncodedSize(document);
        _stageOut.Ensure(max);
        int length = await EncodeAsync(document, _stageOut.View);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, length);
    }

    /// <summary>Write <paramref name="document"/> and return the file as a JS <see cref="Uint8Array"/> (browser accelerators only; the caller disposes it).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeToUint8ArrayAsync(PsdDocument document)
    {
        int max = GetMaxEncodedSize(document);
        _stageOut.Ensure(max);
        int length = await EncodeAsync(document, _stageOut.View);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, length);
    }

    /// <summary>Release kernel resources and buffers.</summary>
    public void Dispose()
    {
        _deflate.Dispose();
        _stageIn.Dispose(); _stageOut.Dispose(); _bytes.Dispose(); _jobs.Dispose(); _planes.Dispose(); _rowLengths.Dispose(); _rowOffsets.Dispose();
        _sums.Dispose(); _totals.Dispose(); _words.Dispose(); _streams.Dispose(); _blockAt.Dispose();
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The blocks of an LZ4 frame at every level, with blocks of every size, of their own or linked - all but what Lz4FrameCompressorGpu's own kernel does (the
// fast levels with blocks of 64 KB of their own). Byte-identical with liblz4 1.10.0.
//
// The input goes through in waves of whole blocks. For each wave:
//   levels 3 to 12        chains and repeats of all positions (Lz4RepeatKernels), then the matches, in rounds (Lz4ParseKernels)
//   levels 0 to 2         the matches with a table for each 64 KB, in rounds (Lz4TableKernels)
//   all                   sizes, places and bytes of the blocks (Lz4SequenceKernels)
// How many rounds a wave needs is up to the data, so the host launches some, and reads whether the last one still had something to do.
//
// Two of liblz4's habits need another pass over a wave when a block does not shrink:
//   - linked blocks, levels 0 to 2: the next block begins with the table as it was when the block was given up (Lz4TableKernels.StopKernel)
//   - blocks of their own, levels 10 to 12, for decompression speed: behind such a block liblz4 forgets that setting for the rest of the frame.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using L = SpawnDev.Codecs.Compression.Lz4.Lz4RepeatKernels;
using M = SpawnDev.Codecs.Compression.Lz4.Lz4Meta;
using P = SpawnDev.Codecs.Compression.Lz4.Lz4ParseKernels;
using Q = SpawnDev.Codecs.Compression.Lz4.Lz4SequenceKernels;
using T = SpawnDev.Codecs.Compression.Lz4.Lz4TableKernels;

namespace SpawnDev.Codecs.Compression.Lz4;

internal sealed class Lz4BlockEncoder : IDisposable
{
    /// <summary>Bytes of a wave (or one block, if that is more). At levels 3 to 9 a byte takes about 20 bytes of working memory, at levels 10 to 12 about 27, at levels 0 to 2 about 10.</summary>
    private const int DesktopWave = 8 << 20, BrowserWave = 4 << 20;
    /// <summary>Steps of a thread in one launch.</summary>
    private const int DesktopBudget = 1 << 16, BrowserBudget = 1 << 15;
    /// <summary>Bytes of a segment at levels 3 to 9, and at levels 10 to 12, where each has a table of prices.</summary>
    private const int SearchSegmentBits = 12, OptimalSegmentBits = 13;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly int _wave, _budget, _lanes;

    private Task? _blockLoad, _chainLoad, _tableLoad, _fastLoad, _middleLoad, _stopLoad, _checksumLoad;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _sum = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _sizes = null!, _places = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _sumSizes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _check = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _blockSizes = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _layout = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int> _tokens = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int> _literals = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int> _headers = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int> _checksum = null!;

    private Action<Index1D, ArrayView<int>, int> _clearHeads = null!, _clearTops = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _chains = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _link = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _scan = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _join = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _reach = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _keepLinks = null!;
    private Action<Index1D, ArrayView<int>, int> _keepHeads = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _init = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _enter = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _step = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _count = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _gather = null!;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _initTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clearTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _pass = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _enterTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _open = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _fast = null!, _middle = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _countLists = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _gatherLists = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _stop = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _keepTables = null!;

    // all levels
    private readonly StageBuffer<int> _state, _signals, _firsts, _stops, _sequences, _sums, _blocks, _checksums;
    // levels 3 to 12
    private readonly StageBuffer<int> _links, _runs, _heads, _edges, _tops, _slots, _prices;
    // levels 0 to 2
    private readonly StageBuffer<int> _entering, _leaving, _lists, _differs;

    /// <summary>Loads nothing yet. <paramref name="waveBytes"/> is the wave's size at most (rounded to whole blocks).</summary>
    public Lz4BlockEncoder(Accelerator accelerator, long waveBytes)
    {
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        bool browser = OperatingSystem.IsBrowser();
        _wave = (int)Math.Min(waveBytes, browser ? BrowserWave : DesktopWave);
        _budget = browser ? BrowserBudget : DesktopBudget;
        _lanes = Math.Min(L.ChainLanes, accelerator.MaxNumThreadsPerGroup);
        _state = new(accelerator);
        _signals = new(accelerator);
        _firsts = new(accelerator);
        _stops = new(accelerator);
        _sequences = new(accelerator);
        _sums = new(accelerator);
        _blocks = new(accelerator);
        _checksums = new(accelerator);
        _links = new(accelerator);
        _runs = new(accelerator);
        _heads = new(accelerator);
        _edges = new(accelerator);
        _tops = new(accelerator);
        _slots = new(accelerator);
        _prices = new(accelerator);
        _entering = new(accelerator);
        _leaving = new(accelerator);
        _lists = new(accelerator);
        _differs = new(accelerator);
    }

    /// <summary>Tests: rounds of the last call, and its waves that went through again because a block did not shrink.</summary>
    internal int Rounds { get; private set; }
    /// <inheritdoc cref="Rounds"/>
    internal int Passes { get; private set; }
    /// <summary>Tests: another number of steps a launch.</summary>
    internal int? Budget { get; set; }

    /// <summary>True if this class writes the blocks, and not the kernel that <see cref="Lz4FrameCompressorGpu"/> has for blocks of 64 KB at the fast levels.</summary>
    public static bool Writes(Lz4FrameOptions options, int length)
        => options.Level > 1 || options.BlockSizeId(length) != (int)Lz4BlockSize.Max64KB || (options.LinkedBlocks && length > 1 << 16);

    /// <summary>The settings that the kernels read, into <paramref name="meta"/>, which has the frame's already.</summary>
    public static void Describe(int[] meta, Lz4FrameOptions o, int length)
    {
        int id = o.BlockSizeId(length);
        int level = o.Level;
        meta[M.BlockId] = id;
        meta[M.BlockShift] = 8 + 2 * id;
        meta[M.Linked] = o.LinkedBlocks && length > 1 << (8 + 2 * id) ? 1 : 0;
        if (level < 3)
        {
            meta[M.SegmentShift] = T.SegmentBits;
            meta[M.TableSize] = level == 2 ? T.MiddleTable : T.FastTable;
            meta[M.Middle] = level == 2 ? 1 : 0;
            meta[M.FastRule] = level == 2 ? 0 : 1;
            return;
        }
        meta[M.Attempts] = level switch { 10 => 96, 11 => 512, 12 => 16384, _ => 1 << (level - 1) };
        meta[M.Sufficient] = level switch { 10 => 64, 11 => 128, 12 => P.Window - 1, _ => 0 };
        meta[M.Optimal] = level >= 10 ? 1 : 0;
        meta[M.Full] = level == 12 ? 1 : 0;
        // LZ4 only looks for runs when it takes more than 128 attempts, and at levels 10 to 12
        meta[M.Pattern] = level >= 9 ? 1 : 0;
        meta[M.SegmentShift] = level >= 10 ? OptimalSegmentBits : SearchSegmentBits;
        meta[M.SlotsPerSegment] = (1 << meta[M.SegmentShift]) / 4 + (level >= 10 ? P.OptimalOverhang : P.Overhang);
    }

    /// <summary>Loads the kernels that calls with these options need.</summary>
    public Task EnsureKernelsAsync(Lz4FrameOptions o)
    {
        var a = _accelerator;
        var loads = new List<Func<Task>>
        {
            () => KernelLoadBatch.Once(ref _blockLoad, a,
                async () => _sum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Q.SumKernel),
                async () => _sizes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.SizesKernel),
                async () => _sumSizes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Q.SumSizesKernel),
                async () => _places = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.PlacesKernel),
                async () => _check = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.CheckKernel),
                async () => _blockSizes = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Q.BlocksKernel),
                async () => _layout = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Q.LayoutKernel),
                async () => _tokens = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(Q.TokensKernel),
                async () => _literals = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int>(Q.LiteralsKernel),
                async () => _headers = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(Q.HeadersKernel)),
        };
        if (o.BlockChecksum)
            loads.Add(() => KernelLoadBatch.Once(ref _checksumLoad, a,
                async () => _checksum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int>(Q.ChecksumKernel)));
        if (o.Level >= 3)
        {
            loads.Add(() => KernelLoadBatch.Once(ref _chainLoad, a,
                async () => _clearHeads = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(L.ClearHeadsKernel),
                async () => _chains = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ChainsKernel),
                async () => _link = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.LinkKernel),
                async () => _scan = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ScanKernel),
                async () => _join = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(L.JoinKernel),
                async () => _reach = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ReachKernel),
                async () => _keepLinks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(L.KeepKernel),
                async () => _keepHeads = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(L.KeepHeadsKernel),
                async () => _clearTops = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(P.ClearKernel),
                async () => _init = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(P.InitKernel),
                async () => _enter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.EnterKernel),
                async () => _step = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(P.StepKernel),
                async () => _count = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(P.CountKernel),
                async () => _gather = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(P.GatherKernel)));
            return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
        }
        loads.Add(() => KernelLoadBatch.Once(ref _tableLoad, a,
            async () => _initTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(T.InitKernel),
            async () => _clearTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(T.ClearKernel),
            async () => _pass = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(T.PassKernel),
            async () => _enterTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.EnterKernel),
            async () => _open = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(T.OpenKernel),
            async () => _countLists = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(T.CountKernel),
            async () => _gatherLists = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(T.GatherKernel)));
        if (o.Level == 2)
            loads.Add(() => KernelLoadBatch.Once(ref _middleLoad, a,
                async () => _middle = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.MiddleKernel)));
        else
            loads.Add(() => KernelLoadBatch.Once(ref _fastLoad, a,
                async () => _fast = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.FastKernel)));
        if (o.LinkedBlocks)
            loads.Add(() => KernelLoadBatch.Once(ref _stopLoad, a,
                async () => _stop = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(T.StopKernel),
                async () => _keepTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(T.KeepKernel)));
        return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    /// <summary>
    /// Writes the blocks of the first <paramref name="length"/> bytes of <paramref name="data"/> (at least one) behind the position in <paramref name="meta"/>, which the settings are in
    /// (<paramref name="settings"/> is the host's copy).
    /// </summary>
    public async Task EncodeAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> meta, int[] settings,
        Lz4FrameOptions options)
    {
        int block = 1 << settings[M.BlockShift], segment = 1 << settings[M.SegmentShift];
        int wave = Math.Max(1, _wave / block) * block;
        int most = Math.Min(length, wave);
        int segments = (most + segment - 1) / segment, blocks = (most + block - 1) / block;
        bool chains = options.Level >= 3, optimal = options.Level >= 10, linked = settings[M.Linked] != 0;
        _signals.Ensure(M.SignalInts);
        _firsts.Ensure(segments + 1);
        _stops.Ensure(blocks);
        // no two sequences start within four bytes
        _sequences.Ensure((most / 4 + 2L) * Q.SequenceInts);
        _sums.Ensure(most / 4 / Q.Chunk + 2);
        _blocks.Ensure((long)blocks * Q.BlockInts);
        if (options.BlockChecksum) _checksums.Ensure((long)blocks * Xxh32Gpu.StateInts);
        if (chains)
        {
            int groups = (most + L.Segment - 1) / L.Segment;
            _links.Ensure((long)L.Segment + most);
            _runs.Ensure((long)L.Segment + most);
            _heads.Ensure((groups + 1L) << L.HashBits);
            _edges.Ensure(((most + L.Chunk - 1) / L.Chunk + 2L) * L.EdgeInts);
            _tops.Ensure(most);
            _slots.Ensure(2L * segments * settings[M.SlotsPerSegment]);
            _prices.Ensure(optimal ? (long)segments * P.PriceInts : 1);
            _state.Ensure((long)segments * P.StateInts);
            _clearHeads(1 << L.HashBits, _heads.View, 0);
        }
        else
        {
            int size = settings[M.TableSize];
            _entering.Ensure((segments + 1L) * size);
            _leaving.Ensure((segments + 1L) * size);
            _lists.Ensure((long)segments * T.MaxSequences * T.ListInts);
            _differs.Ensure(segments);
            _state.Ensure((segments + 1L) * T.StateInts);
        }
        // the rounds are counted through the whole call: a signal of an earlier one never looks like a new one
        _signals.View.SubView(0, M.SignalInts).CopyFromCPU(new int[M.SignalInts]);
        Rounds = 0;
        Passes = 0;
        // Behind a block that does not shrink liblz4 forgets that it was to favour decompression speed.
        int favorUntil = optimal && options.FavorDecompressionSpeed ? length : 0;
        for (int from = 0; from < length;)
        {
            int n = Math.Min(wave, length - from);
            int waveSegments = (n + segment - 1) / segment, waveBlocks = (n + block - 1) / block;
            bool more = from + n < length;
            int count;
            if (chains)
            {
                await ChainAsync(data, meta, from, n);
                count = await ParseAsync(data, meta, from, n, 0, segment, waveSegments, waveBlocks, favorUntil);
                await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                if (favorUntil > from && !linked)
                {
                    int stored = (await ReadSignalsAsync())[M.FirstStored];
                    if (stored < waveBlocks)
                    {
                        int until = (int)Math.Min(length, from + (stored + 1L) * block);
                        if (until < favorUntil)
                        {
                            favorUntil = until;
                            if (until < from + n)
                            {
                                Passes++;
                                count = await ParseAsync(data, meta, from, n, (until - from) / segment, segment, waveSegments, waveBlocks, favorUntil);
                                await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                            }
                        }
                    }
                }
                if (more)
                {
                    _keepLinks(L.Segment, _links.View, _runs.View, n);
                    _keepHeads(1 << L.HashBits, _heads.View, n / L.Segment);
                }
            }
            else
            {
                int size = settings[M.TableSize], tableChunks = waveSegments * (size / T.Chunk);
                _initTables(waveSegments, _state.View, meta, from);
                _clearTables(tableChunks, _entering.View, _leaving.View, _state.View, meta, from);
                while (true)
                {
                    count = await TablesAsync(data, meta, from, waveSegments, waveBlocks, tableChunks, options.Level == 2);
                    await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                    if (!linked) break;
                    int pass = ++Passes;
                    _stop(waveBlocks, _state.View, _firsts.View, _stops.View, _signals.View, meta, from, waveSegments, pass);
                    if ((await ReadSignalsAsync())[M.Changed] != pass) break;
                }
                if (more && linked) _keepTables(size, _leaving.View, _state.View, meta, waveSegments);
            }
            await WriteAsync(data, output, meta, from, n, waveSegments, waveBlocks, count, options.BlockChecksum ? block : 0);
            from += n;
        }
    }

    private async Task<int[]> ReadSignalsAsync()
    {
        await _accelerator.SynchronizeAsync();
        return await _signals.View.SubView(0, M.SignalInts).CopyToHostAsync();
    }

    /// <summary>Chains and repeats of the wave's positions.</summary>
    private async Task ChainAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int n)
    {
        int groups = (n + L.Segment - 1) / L.Segment, chunks = (n + L.Chunk - 1) / L.Chunk;
        _clearHeads(groups << L.HashBits, _heads.View, 1 << L.HashBits);
        _chains(new KernelConfig(groups, _lanes), data, _links.View, _heads.View, meta, from);
        await _pacer.LaunchedAsync();
        _link(n, data, _links.View, _heads.View, meta, from);
        _scan(chunks, data, _links.View, _runs.View, _edges.View, meta, from);
        _join(1, _links.View, _runs.View, _edges.View, from, chunks);
        _reach(chunks, _links.View, _runs.View, _edges.View, meta, from);
        await _pacer.LaunchedAsync();
    }

    /// <summary>Levels 3 to 12: the matches from segment <paramref name="first"/> on, and the list of all sequences of the wave. Returns their number.</summary>
    private async Task<int> ParseAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int n, int first, int segment, int segments, int blocks, int favorUntil)
    {
        int cleared = first * segment;
        _init(segments - first, _state.View, meta, from, first);
        _clearTops(n - cleared, _tops.View, cleared);
        int count = await RoundsAsync(() =>
        {
            _enter(segments, _state.View, _signals.View, meta, from, Rounds);
            _step(segments, data, _links.View, _runs.View, _tops.View, _slots.View, _prices.View, _state.View, meta, from, favorUntil, Budget ?? _budget);
        }, () => _count(segments, _slots.View, _firsts.View, meta), segments, blocks);
        _gather(segments, _slots.View, _firsts.View, _sequences.View, meta, from);
        return count;
    }

    /// <summary>Levels 0 to 2: the matches, and the list of all sequences of the wave. Returns their number.</summary>
    private async Task<int> TablesAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int segments, int blocks, int tableChunks, bool middle)
    {
        var step = middle ? _middle : _fast;
        int count = await RoundsAsync(() =>
        {
            _pass(tableChunks, _entering.View, _leaving.View, _state.View, _differs.View, meta, from);
            _enterTables(segments, _state.View, _differs.View, _signals.View, meta, from, Rounds);
            _open(tableChunks, _entering.View, _leaving.View, _state.View, meta);
            step(segments, data, _leaving.View, _lists.View, _state.View, meta, from, Budget ?? _budget);
        }, () => _countLists(segments, _state.View, _firsts.View), segments, blocks);
        _gatherLists(segments, _lists.View, _firsts.View, _sequences.View);
        return count;
    }

    /// <summary>Launches rounds until the last one has had nothing to do. Returns the number of sequences.</summary>
    private async Task<int> RoundsAsync(Action round, Action count, int segments, int blocks)
    {
        int batch = 4;
        while (true)
        {
            for (int i = 0; i < batch; i++)
            {
                Rounds++;
                round();
                await _pacer.LaunchedAsync();
            }
            // if this was enough, the numbers of the segments' sequences are right as well
            count();
            _sum(1, _firsts.View, _stops.View, _signals.View, segments, blocks);
            var signals = await ReadSignalsAsync();
            if (signals[M.Active] < Rounds) return signals[M.Sequences];
            batch = Math.Min(2 * batch, LaunchPacer.WaitEvery);
        }
    }

    /// <summary>What the wave's sequences and blocks take, and which blocks are stored as they are.</summary>
    private async Task SizesAsync(ArrayView<int> meta, int from, int segments, int blocks, int count)
    {
        int chunks = (count + Q.Chunk - 1) / Q.Chunk;
        if (count > 0) _sizes(chunks, _sequences.View, _sums.View, meta, count);
        _sumSizes(1, _sequences.View, _sums.View, chunks, count);
        if (count > 0)
        {
            _places(chunks, _sequences.View, _sums.View, meta, count);
            _check(count, _sequences.View, _firsts.View, _stops.View, meta, from);
        }
        _blockSizes(blocks, _sequences.View, _firsts.View, _stops.View, _blocks.View, _signals.View, meta, from, segments);
        await _pacer.LaunchedAsync();
    }

    /// <summary>The wave's blocks into the frame; with their checksums if <paramref name="checkedBytes"/> (a block's size) is not 0.</summary>
    private async Task WriteAsync(ArrayView<byte> data, ArrayView<byte> output, ArrayView<int> meta, int from, int n, int segments, int blocks, int count, int checkedBytes)
    {
        _layout(1, _blocks.View, meta, from, blocks);
        if (count > 0) _tokens(count, _sequences.View, _firsts.View, _blocks.View, output, meta, from);
        _literals((n + Q.Chunk - 1) / Q.Chunk, data, _sequences.View, _firsts.View, _blocks.View, output, meta, from, segments);
        _headers(blocks, _blocks.View, output, meta, from);
        await _pacer.LaunchedAsync();
        for (int step = 0; step * 16L * Q.ChecksumStripes < checkedBytes; step++)
        {
            _checksum(blocks, _blocks.View, _checksums.View, output, meta, from, step);
            await _pacer.LaunchedAsync();
        }
    }

    public void Dispose()
    {
        foreach (var b in new[]
        {
            _state, _signals, _firsts, _stops, _sequences, _sums, _blocks, _checksums, _links, _runs, _heads, _edges, _tops, _slots, _prices, _entering, _leaving, _lists, _differs,
        }) b.Dispose();
    }
}

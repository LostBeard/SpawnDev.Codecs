// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// GDeflate compressor on the accelerator (Microsoft DirectStorage's streams of tiles), at all levels of Microsoft's reference and with the reference's bytes.
//
// The input is cut into tiles of 64 KB that know nothing of each other; they go through in waves:
//   levels 1 to 7         chains and the longest match of every position (GDeflateMatchKernels), then the matches in order (GDeflateParseKernels.WalkKernel)
//   levels 8 to 12        a tree for each hash and all matches of every position, the ends of the blocks, then the cheapest path through each block, in rounds
//   all                   codes and kind of each block, the 32 streams of each tile, and the tiles behind each other (GDeflateBlockKernels)
// How many launches a wave needs is up to the data, so the host launches some, and reads whether the last one still had something to do. Nothing else but the stream's length
// crosses to the host.
//
// API shape: the same three overloads as the codecs (ArrayView1D / managed / browser TypedArray).

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using B = SpawnDev.Codecs.Compression.GDeflate.GDeflateBlockKernels;
using F = SpawnDev.Codecs.Compression.GDeflate.GDeflateMatchKernels;
using M = SpawnDev.Codecs.Compression.GDeflate.GDeflateMeta;
using P = SpawnDev.Codecs.Compression.GDeflate.GDeflateParseKernels;

namespace SpawnDev.Codecs.Compression.GDeflate;

/// <summary>GDeflate (DirectStorage tile stream) compressor on the accelerator, byte-identical with Microsoft's reference at every level.</summary>
public sealed class GDeflateCompressorGpu : IDisposable
{
    /// <summary>Input bytes of every tile but the last.</summary>
    public const int TileSize = GDeflateDecompressorGpu.TileSize;
    /// <summary>
    /// Tiles compressed at once when the constructor's wave is 0, on desktop accelerators and in browsers. A tile takes 0.6 to 0.9 MB of working memory at levels up to 7. At
    /// levels 8 to 12 it takes 2.5 MB, and a desktop accelerator gets a quarter as many.
    /// </summary>
    public const int DesktopWave = 512, BrowserWave = 64;
    /// <summary>Most tiles a stream can hold (16-bit tile count).</summary>
    public const int MaxTiles = 65535;
    /// <summary>
    /// Levels: <see cref="Stored"/>, then 1 (fastest) to 12 (smallest) as in Microsoft's reference; 1 to 4 take the first good match, 5 to 7 look whether the next position has a
    /// better one, 8 to 12 look for the cheapest of all ways through a block.
    /// </summary>
    public const int MinLevel = HuffmanOnly, MaxLevel = 12, DefaultLevel = 6, Stored = 0;
    /// <summary>A level that the reference does not have, and by far the fastest: no matches, only codes for the bytes. For data without repeats, such as the weights of a neural network.</summary>
    public const int HuffmanOnly = -1;

    // libdeflate's settings of levels 0 to 12: steps of a search, the length that ends it, and how often levels 8 to 12 look for the way through a block
    private static readonly int[] Depths = { 0, 2, 6, 12, 24, 20, 40, 100, 12, 16, 30, 60, 100 };
    private static readonly int[] NiceLengths = { 0, 8, 10, 14, 24, 30, 65, 130, 20, 26, 50, 80, 133 };
    private static readonly int[] PathPasses = { 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 2, 3, 4 };

    /// <summary>Room for the matches of a tile at levels 8 to 12, for each byte. Text and pictures have one to two; a wave whose tiles have more goes through again with fewer tiles.</summary>
    private const int MatchesPerByte = 4;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly int _wave, _slotBytes;
    // how much goes into one launch: steps of the searches of all threads, tiles whose trees are made, tiles with tables, and steps of a thread
    private readonly int _searchSteps, _treeTiles, _tableTiles, _walkBudget, _treeBudget;

    private Task? _load, _literalsLoad, _searchLoad, _treeLoad;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _init = null!;
    private Action<Index1D, ArrayView<int>, int> _fill = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int> _literals = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _chains = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _search = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _walk = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _treeChains = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
        int, int, int, int, int> _tree = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _blocks = null!;
    private Action<Index1D, ArrayView<int>> _guess = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _path = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _publish = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _turn = null!;
    private Action<KernelConfig, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _plan = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _emit = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _layout = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int> _copy = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _header = null!;

    private readonly StageBuffer<int> _job, _signals, _state, _codes, _heads, _changed;
    // An int for each byte of the wave. Levels 1 to 7: links, tokens, the matches behind a match. Levels 8 to 12: links, list of hashes, next position, children and the matches'
    // places; then prices as the other segments know them, ways, prices, exits and in the end tokens.
    private readonly StageBuffer<int> _first, _second, _third, _fourth, _fifth;
    private readonly StageBuffer<int> _pool;
    private readonly StageBuffer<byte> _slots, _stageIn, _stageOut;
    private int[] _signalled = System.Array.Empty<int>();

    /// <summary>
    /// Compiles no kernels and allocates no working memory yet (see <see cref="WarmUpAsync"/>). <paramref name="wave"/>: tiles compressed at once; 0 picks
    /// <see cref="DesktopWave"/> or <see cref="BrowserWave"/> by accelerator.
    /// </summary>
    public GDeflateCompressorGpu(Accelerator accelerator, int wave = 0)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (wave < 0 || wave > 4096) throw new ArgumentOutOfRangeException(nameof(wave));
        bool browser = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        _wave = wave;
        Browser = browser;
        _searchSteps = browser ? 1 << 24 : 1 << 27;
        _treeTiles = browser ? 16 : 64;
        _tableTiles = browser ? 32 : 64;
        _walkBudget = browser ? 1 << 14 : 1 << 16;
        _treeBudget = browser ? 1 << 11 : 1 << 12;
        // A multiple of 4: every word of a tile then belongs to one thread.
        _slotBytes = (B.MostBytes(TileSize) + 3) & ~3;
        _job = new(accelerator);
        _signals = new(accelerator);
        _state = new(accelerator);
        _codes = new(accelerator);
        _heads = new(accelerator);
        _changed = new(accelerator);
        _first = new(accelerator);
        _second = new(accelerator);
        _third = new(accelerator);
        _fourth = new(accelerator);
        _fifth = new(accelerator);
        _pool = new(accelerator);
        _slots = new(accelerator);
        _stageIn = new(accelerator);
        _stageOut = new(accelerator);
    }

    private bool Browser { get; }

    /// <summary>Tests: launches that were repeated until nothing was left to do, in the last call, and its waves that went through again because their matches had no room.</summary>
    internal int Rounds { get; private set; }
    /// <inheritdoc cref="Rounds"/>
    internal int Repeats { get; private set; }
    /// <summary>Tests: other numbers of steps a launch, and of matches that a tile has room for at first.</summary>
    internal int? Budget { get; set; }
    /// <inheritdoc cref="Budget"/>
    internal int? Room { get; set; }

    /// <summary>Compiles the kernels of a level now (the first call does otherwise). Awaited loads: each compile yields to the browser's event loop first.</summary>
    public Task WarmUpAsync(int level = DefaultLevel)
    {
        CheckLevel(level);
        var a = _accelerator;
        var loads = new List<Func<Task>>
        {
            () => KernelLoadBatch.Once(ref _load, a,
                async () => _init = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(P.InitKernel),
                async () => _emit = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(B.EmitKernel),
                async () => _layout = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(B.LayoutKernel),
                async () => _copy = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>(B.CopyKernel),
                async () => _header = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(B.HeaderKernel),
                async () => _fill = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(M.FillKernel),
                async () => _plan = await a.LoadStreamKernelAsync<ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(B.PlanKernel)),
        };
        if (level == HuffmanOnly)
            loads.Add(() => KernelLoadBatch.Once(ref _literalsLoad, a,
                async () => _literals = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int>(P.LiteralsKernel)));
        if (level is > 0 and < 8)
            loads.Add(() => KernelLoadBatch.Once(ref _searchLoad, a,
                async () => _chains = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(F.ChainsKernel),
                async () => _search = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(F.SearchKernel),
                async () => _walk = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(P.WalkKernel)));
        if (level >= 8)
            loads.Add(() => KernelLoadBatch.Once(ref _treeLoad, a,
                async () => _treeChains = await a.LoadStreamKernelAsync<
                    ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(F.TreeChainsKernel),
                async () => _tree = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>,
                    int, int, int, int, int>(F.TreeKernel),
                async () => _blocks = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(P.BlocksKernel),
                async () => _guess = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(P.GuessKernel),
                async () => _path = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(P.PathKernel),
                async () => _publish = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(P.PublishKernel),
                async () => _turn = await a.LoadStreamKernelAsync<
                    ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.TurnKernel)));
        // started together: the browser builds their pipelines side by side
        return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    private static void CheckLevel(int level)
    {
        if (level < MinLevel || level > MaxLevel) throw new ArgumentOutOfRangeException(nameof(level), $"{level}: the levels are {MinLevel} (codes only), 0 (stored) and 1 to {MaxLevel}.");
    }

    /// <summary>Largest stream <paramref name="length"/> input bytes can produce.</summary>
    public static long GetMaxCompressedSize(long length)
    {
        long tiles = Math.Max(1, (length + TileSize - 1) / TileSize);
        return 8 + 4 * tiles + tiles * B.MostBytes(TileSize);
    }

    // ------------------------------------------------------------------
    // Overloads
    // ------------------------------------------------------------------

    /// <summary>
    /// Compresses the first <paramref name="length"/> bytes (at least 1) of <paramref name="input"/> into a GDeflate tile stream at the start of <paramref name="output"/> (at
    /// least <see cref="GetMaxCompressedSize"/> bytes); returns the stream's length. <paramref name="level"/>: 0 (stored) to 12 as in Microsoft's reference, or
    /// <see cref="HuffmanOnly"/>.
    /// </summary>
    public async Task<int> CompressAsync(ArrayView1D<byte, Stride1D.Dense> input, int length, ArrayView1D<byte, Stride1D.Dense> output, int level = DefaultLevel)
    {
        CheckLevel(level);
        if (length < 1 || length > input.Length) throw new ArgumentOutOfRangeException(nameof(length), $"{length} bytes; the input holds {input.Length} (GDeflate streams hold at least one byte).");
        int tiles = (int)((length + (long)TileSize - 1) / TileSize);
        if (tiles > MaxTiles) throw new ArgumentOutOfRangeException(nameof(length), $"At most {MaxTiles} tiles ({(long)MaxTiles * TileSize} bytes) per stream.");
        long cap = GetMaxCompressedSize(length);
        if (cap > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(length), "The stream must stay under 2 GiB per call.");
        if (output.Length < cap) throw new ArgumentException($"The output holds {output.Length} bytes; {cap} are needed (GetMaxCompressedSize).", nameof(output));
        await WarmUpAsync(level);

        bool trees = level >= 8, lazy = level is >= 5 and < 8;
        int wave = _wave != 0 ? _wave : Browser ? BrowserWave : trees ? DesktopWave / 4 : DesktopWave;
        wave = Math.Min(wave, tiles);
        int room = Room ?? MatchesPerByte * TileSize;
        long positions = (long)wave * TileSize;

        var job = new int[M.JobInts];
        job[M.Length] = length;
        job[M.Tiles] = tiles;
        job[M.Depth] = level > 0 ? Depths[level] : 0;
        job[M.Nice] = level > 0 ? NiceLengths[level] : TileSize;
        job[M.Lazy] = lazy ? 1 : 0;
        job[M.Passes] = level > 0 ? PathPasses[level] : 0;
        job[M.Pool] = room;
        job[M.Hash3Bits] = trees ? 16 : 15;
        job[M.Plain] = level == Stored ? M.PlainStored : level == HuffmanOnly ? M.PlainCodes : 0;
        job[M.OutPosition] = 8 + 4 * tiles;
        _job.Ensure(M.JobInts).SubView(0, M.JobInts).CopyFromCPU(job);
        _state.Ensure((long)wave * M.StateInts);
        _signals.Ensure(M.Used + wave);
        _slots.Ensure((long)wave * _slotBytes);
        _codes.Ensure((long)wave * M.CodeInts);
        _second.Ensure(level != Stored ? positions : 1);
        _third.Ensure(lazy || trees ? positions : 1);
        if (level > 0)
        {
            _first.Ensure(positions);
            _heads.Ensure((long)Math.Min(wave, _tableTiles) * F.HeadInts);
        }
        if (trees)
        {
            _fourth.Ensure(positions);
            _fifth.Ensure(positions);
            _changed.Ensure((long)wave * M.Segments);
            _pool.Ensure((long)wave * room);
        }
        // where the tokens are in the end
        var tokens = trees ? _fourth : _second;
        Rounds = 0;
        Repeats = 0;

        var data = input.SubView(0, length);
        _header(1, output, _job.View);
        int first = 0;
        while (first < tiles)
        {
            int count = Math.Min(wave, tiles - first), blocks = 1;
            if (trees) count = (int)Math.Min(count, _pool.View.Length / room);
            _init(count, _state.View, _job.View, first);
            if (level == HuffmanOnly) _literals(count * TileSize, data, _second.View, _job.View, first);
            if (level > 0)
            {
                _fill(M.Used + count, _signals.View, 0);
                if (trees)
                {
                    int needed = await TreesAsync(data, first, count, room);
                    if (needed > room)
                    {
                        // Nothing is queued now. So many tiles as there is room for go through again; and one always gets it.
                        Repeats++;
                        room = needed;
                        _pool.Ensure(room);
                        _job.View.SubView(M.Pool, 1).CopyFromCPU(new[] { room });
                        continue;
                    }
                    await PathAsync(data, first, count);
                }
                else await WalkAsync(data, first, count, level);
                // nothing is queued now
                blocks = _signalled[M.MostBlocks];
                _codes.Ensure((long)count * blocks * M.CodeInts);
            }
            if (level != Stored)
            {
                _plan(new KernelConfig(count * blocks, Lanes(B.PlanLanes)), tokens.View, _state.View, _codes.View, blocks);
            }
            _emit(new KernelConfig(count, B.Streams), data, _slots.View, tokens.View, _state.View, _codes.View, _job.View, first, blocks, _slotBytes);
            _layout(1, output, _state.View, _job.View, first, count);
            _copy(count * _slotBytes, _slots.View, output, _state.View, _slotBytes);
            await _pacer.LaunchedAsync();
            first += count;
        }
        await _accelerator.SynchronizeAsync();
        var result = await _job.View.SubView(M.OutPosition, 2).CopyToHostAsync();
        if (result[1] != 0) throw new InvalidOperationException("GDeflate compressor: a tile overflowed its slot (bug).");
        return result[0];
    }

    /// <summary>Compresses <paramref name="data"/> (at least 1 byte) into a new GDeflate stream.</summary>
    public async Task<byte[]> CompressAsync(ReadOnlyMemory<byte> data, int level = DefaultLevel)
    {
        var src = _stageIn.Ensure(Math.Max(1, data.Length));
        var dst = _stageOut.Ensure(GetMaxCompressedSize(data.Length));
        if (data.Length > 0) DeviceTransfer.Upload(src, data.Span);
        int n = await CompressAsync(src, data.Length, dst, level);
        return await DeviceTransfer.DownloadAsync(dst, n);
    }

    /// <summary>Compresses the bytes of <paramref name="data"/> into a new GDeflate stream (never on the .NET heap); the caller disposes the result.</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> CompressAsync(TypedArray data, int level = DefaultLevel)
    {
        ArgumentNullException.ThrowIfNull(data);
        if (data.ByteLength > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(data), "At most 2^31 - 1 bytes per call.");
        int length = (int)data.ByteLength;
        var src = _stageIn.Ensure(Math.Max(1, length));
        var dst = _stageOut.Ensure(GetMaxCompressedSize(length));
        if (length > 0) DeviceTransfer.Upload(src, data);
        int n = await CompressAsync(src, length, dst, level);
        return await DeviceTransfer.DownloadUint8ArrayAsync(dst, n);
    }

    // ------------------------------------------------------------------
    // The stages of a wave
    // ------------------------------------------------------------------

    private int Lanes(int wanted) => Math.Min(wanted, _accelerator.MaxNumThreadsPerGroup);

    /// <summary>Repeats a launch, which gets the number of its round, until one had nothing left to do. Then nothing is queued, and the signals are read.</summary>
    private async Task RoundsAsync(int batch, Func<int, ValueTask> launch)
    {
        do
        {
            for (int i = 0; i < batch; i++)
            {
                Rounds++;
                await launch(Rounds);
            }
            batch = Math.Min(2 * batch, LaunchPacer.WaitEvery);
            await _accelerator.SynchronizeAsync();
            _signalled = await _signals.View.SubView(0, M.Used).CopyToHostAsync();
        }
        while (_signalled[M.Unfinished] == Rounds);
    }

    /// <summary>Levels 1 to 7: the tokens of the wave.</summary>
    private async Task WalkAsync(ArrayView<byte> data, int first, int count, int level)
    {
        for (int from = 0; from < count; from += _tableTiles)
        {
            int some = Math.Min(_tableTiles, count - from);
            _fill(some * F.HeadInts, _heads.View, 0);
            _chains(new KernelConfig(some, Lanes(F.ChainLanes)), data, _first.View, _heads.View, _job.View, first, from);
            await _pacer.LaunchedAsync();
        }
        int positions = count * TileSize, most = Math.Max(1, _searchSteps / Depths[level]);
        for (int from = 0; from < positions; from += most)
        {
            _search(Math.Min(most, positions - from), data, _first.View, _second.View, _third.View, _job.View, first, from);
            await _pacer.LaunchedAsync();
        }
        int budget = Budget ?? _walkBudget;
        await RoundsAsync(Math.Max(1, Math.Min(LaunchPacer.WaitEvery, TileSize / budget)), round =>
        {
            _walk(count, data, _second.View, _third.View, _state.View, _signals.View, _job.View, first, round, budget);
            return _pacer.LaunchedAsync();
        });
    }

    /// <summary>Levels 8 to 12: all matches of all positions of the wave. Returns the matches that a tile needs room for, if there was too little.</summary>
    private async Task<int> TreesAsync(ArrayView<byte> data, int first, int count, int room)
    {
        for (int from = 0; from < count; from += _tableTiles)
        {
            int some = Math.Min(_tableTiles, count - from);
            _fill(some * F.HeadInts, _heads.View, 0);
            _treeChains(new KernelConfig(some, Lanes(F.ChainLanes)), data, _first.View, _third.View, _second.View, _heads.View, _signals.View, _job.View, first, from);
            await _pacer.LaunchedAsync();
        }
        await _accelerator.SynchronizeAsync();
        int buckets = (await _signals.View.SubView(M.MostBuckets, 1).CopyToHostAsync())[0];
        // a wave of a tile of less than five bytes has none
        if (buckets == 0) return 0;
        int budget = Budget ?? _treeBudget;
        await RoundsAsync(1, async round =>
        {
            for (int from = 0; from < count; from += _treeTiles)
            {
                _tree(Math.Min(_treeTiles, count - from) * buckets, data, _first.View, _third.View, _fourth.View, _fifth.View, _pool.View, _second.View, _signals.View, _job.View,
                    first, from, buckets, round, budget);
                await _pacer.LaunchedAsync();
            }
        });
        return _signalled[M.Needed];
    }

    /// <summary>Levels 8 to 12: the ends of the blocks, and the cheapest path through each of them.</summary>
    private async Task PathAsync(ArrayView<byte> data, int first, int count)
    {
        int budget = Budget ?? _walkBudget;
        await RoundsAsync(Math.Max(1, Math.Min(LaunchPacer.WaitEvery, TileSize / budget)), round =>
        {
            _blocks(count, data, _fifth.View, _pool.View, _state.View, _signals.View, _job.View, first, round, budget);
            return _pacer.LaunchedAsync();
        });
        _guess(count * TileSize, _first.View);
        _fill(count * M.Segments, _changed.View, P.Never);
        await RoundsAsync(4, async round =>
        {
            _path(count * M.Segments, data, _fifth.View, _pool.View, _first.View, _third.View, _second.View, _fourth.View, _state.View, _job.View, first);
            await _pacer.LaunchedAsync();
            _publish(count * TileSize, _first.View, _third.View, _state.View, _changed.View);
            _turn(new KernelConfig(count, Lanes(P.TurnLanes)), data, _second.View, _fourth.View, _state.View, _changed.View, _signals.View, _job.View, first, round);
            await _pacer.LaunchedAsync();
        });
    }

    /// <summary>Frees the working memory.</summary>
    public void Dispose()
    {
        _job.Dispose();
        _signals.Dispose();
        _state.Dispose();
        _codes.Dispose();
        _heads.Dispose();
        _changed.Dispose();
        _first.Dispose();
        _second.Dispose();
        _third.Dispose();
        _fourth.Dispose();
        _fifth.Dispose();
        _pool.Dispose();
        _slots.Dispose();
        _stageIn.Dispose();
        _stageOut.Dispose();
    }
}

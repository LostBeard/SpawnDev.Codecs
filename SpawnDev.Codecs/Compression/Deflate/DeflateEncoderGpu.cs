// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// zlib 1.3.1's compressor on an accelerator: the same bytes for every level, strategy, window, memory level and dictionary, as zlib, gzip or raw DEFLATE.
// (ZlibCompressorGpu is the other compressor of this library: it cuts the input into independent blocks, which is simpler and faster, and its files are larger.)
//
// The input goes through in waves of segments of 32768 bytes; what the next wave needs of the one before (the last segment's chains, the pending match, the
// symbols of the block that is not full) is carried over. In a wave: the matches of all positions (DeflateMatchKernels), the choice among them
// (DeflateParseKernels), the blocks (DeflateBlockKernels). The host reads back two ints a wave, the number of symbols and the last one, and at levels 1 to 3
// one int a round. No launch does more than a fixed amount of work.

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using B = SpawnDev.Codecs.Compression.DeflateBlockKernels;
using K = SpawnDev.Codecs.Compression.DeflateMatchKernels;
using M = SpawnDev.Codecs.Compression.DeflateMeta;
using P = SpawnDev.Codecs.Compression.DeflateParseKernels;

namespace SpawnDev.Codecs.Compression;

/// <summary>Compresses data to the very bytes zlib 1.3.1 writes with the same settings (<see cref="DeflateEncodeOptions"/>).</summary>
/// <remarks>Not thread-safe: one call at a time per instance.</remarks>
public sealed class DeflateEncoderGpu : IDisposable
{
    /// <summary>Segments of a wave: 4 MB of input, in browsers 1 MB (about 24 bytes of working memory for each).</summary>
    private const int DesktopSegments = 128, BrowserSegments = 32;
    /// <summary>Blocks that are coded together at most.</summary>
    private const int DesktopBlocks = 1024, BrowserBlocks = 256;
    /// <summary>Steps along the chains, or bytes of runs, in one launch.</summary>
    private const int DesktopSteps = 1 << 25, BrowserSteps = 1 << 24;
    /// <summary>Positions and steps in one launch of a single thread.</summary>
    private const int SerialBudget = 1 << 14;
    /// <summary>Levels 1 to 3: a round that gets no further than this is a slow one; after so many of them one thread parses a stretch, twice as long each time.</summary>
    private const int SlowRound = 2048, SlowRounds = 3, FirstStretch = 65536;

    private readonly Accelerator _accelerator;
    private readonly LaunchPacer _pacer;
    private readonly int _segments, _batch, _steps, _lanes, _chainLanes;

    private readonly StageBuffer<int> _meta, _heads, _prev, _matches, _ring, _entries, _symbols, _otherSymbols, _bounds, _inserted, _differs, _table, _blocks;
    private readonly StageBuffer<uint> _words;
    private readonly StageBuffer<byte> _joined, _header, _stageIn, _stageOut;
    private readonly StreamChecksumGpu _checksums;

    private Task? _blockLoad, _chainLoad, _parseLoad, _runLoad, _literalLoad, _roundLoad, _pendingLoad, _storedLoad;

    private Action<KernelConfig, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _count = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _trees = null!;
    private Action<Index1D, ArrayView<uint>> _clearWords = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int> _place = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int, int> _emit = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<byte>, ArrayView<int>> _output = null!;
    private Action<Index1D, ArrayView<uint>, ArrayView<int>> _advance = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _firstBound = null!;
    private Action<Index1D, ArrayView<int>, int> _carryBound = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _carrySymbols = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, int> _copy = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _finish = null!;

    private Action<Index1D, ArrayView<int>, int> _clearHeads = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _chains = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _link = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _search = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _carry = null!;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _resolve = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _enter = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _accept = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _walk = null!;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _runs = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _literals = null!;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _assume = null!;
    private Action<Index1D, ArrayView<int>> _reset = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _flags = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _serialTable = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _serial = null!;

    private Action<Index1D, ArrayView<int>> _pendingStart = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _pending = null!;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int> _storedHeader = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int> _storedData = null!;
    private Action<Index1D, ArrayView<int>, int> _skip = null!;

    /// <summary>An encoder on <paramref name="accelerator"/>. Its kernels are loaded when they are first needed (<see cref="WarmUpAsync"/>).</summary>
    public DeflateEncoderGpu(Accelerator accelerator) : this(accelerator, 0) { }

    /// <summary>Tests: waves of so many segments.</summary>
    internal DeflateEncoderGpu(Accelerator accelerator, int segments)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _pacer = new LaunchPacer(accelerator);
        bool browser = accelerator.AcceleratorType is AcceleratorType.WebGPU or AcceleratorType.WebGL or AcceleratorType.Wasm;
        _segments = segments > 0 ? segments : browser ? BrowserSegments : DesktopSegments;
        _batch = browser ? BrowserBlocks : DesktopBlocks;
        _steps = browser ? BrowserSteps : DesktopSteps;
        _lanes = Math.Min(B.Lanes, accelerator.MaxNumThreadsPerGroup);
        _chainLanes = Math.Min(K.ChainLanes, accelerator.MaxNumThreadsPerGroup);
        _meta = new(accelerator);
        _heads = new(accelerator);
        _prev = new(accelerator);
        _matches = new(accelerator);
        _ring = new(accelerator);
        _entries = new(accelerator);
        _symbols = new(accelerator);
        _otherSymbols = new(accelerator);
        _bounds = new(accelerator);
        _inserted = new(accelerator);
        _differs = new(accelerator);
        _table = new(accelerator);
        _blocks = new(accelerator);
        _words = new(accelerator);
        _checksums = new(accelerator);
        _joined = new(accelerator);
        _header = new(accelerator);
        _stageIn = new(accelerator);
        _stageOut = new(accelerator);
    }

    /// <summary>Tests: rounds (levels 1 to 3) and launches of single threads in the last call.</summary>
    internal int Rounds { get; private set; }
    /// <inheritdoc cref="Rounds"/>
    internal int SerialLaunches { get; private set; }

    // ------------------------------------------------------------------
    // Kernels
    // ------------------------------------------------------------------

    /// <summary>Loads the kernels that calls with these options need.</summary>
    public async Task WarmUpAsync(DeflateEncodeOptions? options = null)
    {
        options ??= new DeflateEncodeOptions();
        options.Validate();
        await EnsureKernelsAsync(options);
    }

    private Task EnsureKernelsAsync(DeflateEncodeOptions o)
    {
        var a = _accelerator;
        var loads = new List<Func<Task>>
        {
            () => KernelLoadBatch.Once(ref _blockLoad, a,
                async () => _copy = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, int>(B.CopyKernel),
                async () => _finish = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(B.FinishKernel),
                async () => _count = await a.LoadStreamKernelAsync<ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(B.CountKernel),
                async () => _trees = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(B.TreesKernel),
                async () => _clearWords = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>>(B.ClearWordsKernel),
                async () => _place = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int>(B.PlaceKernel),
                async () => _emit = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<uint>, ArrayView<int>, int, int>(B.EmitKernel),
                async () => _output = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<byte>, ArrayView<int>>(B.OutputKernel),
                async () => _advance = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<uint>, ArrayView<int>>(B.AdvanceKernel),
                async () => _firstBound = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(B.FirstBoundKernel),
                async () => _carryBound = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(P.CarryBoundKernel),
                async () => _carrySymbols = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(P.CarrySymbolsKernel)),
        };
        loads.Add(() => _checksums.EnsureKernelsAsync(o.Container));
        if (o.Level == 0)
        {
            loads.Add(() => KernelLoadBatch.Once(ref _storedLoad, a,
                async () => _storedHeader = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int>(B.StoredHeaderKernel),
                async () => _storedData = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int>(B.StoredDataKernel),
                async () => _skip = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(B.SkipKernel)));
            return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
        }
        if (o.Strategy == DeflateStrategy.HuffmanOnly)
        {
            loads.Add(() => KernelLoadBatch.Once(ref _literalLoad, a,
                async () => _literals = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.LiteralsKernel)));
            return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
        }
        loads.Add(() => KernelLoadBatch.Once(ref _parseLoad, a,
            async () => _resolve = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(P.ResolveKernel),
            async () => _enter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(P.EntriesKernel),
            async () => _accept = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.AcceptKernel),
            async () => _walk = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(P.WalkKernel)));
        if (o.Strategy == DeflateStrategy.Rle)
        {
            loads.Add(() => KernelLoadBatch.Once(ref _runLoad, a,
                async () => _runs = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(K.RunsKernel)));
            return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
        }
        loads.Add(() => KernelLoadBatch.Once(ref _chainLoad, a,
            async () => _clearHeads = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(K.ClearHeadsKernel),
            async () => _chains = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(K.ChainsKernel),
            async () => _link = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(K.LinkKernel),
            async () => _search = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(K.SearchKernel),
            async () => _carry = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(P.CarryKernel)));
        if (o.Level <= 3)
            loads.Add(() => KernelLoadBatch.Once(ref _roundLoad, a,
                async () => _assume = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(P.AssumeKernel),
                async () => _reset = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(P.ResetKernel),
                async () => _flags = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(P.FlagsKernel),
                async () => _serialTable = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.SerialTableKernel),
                async () => _serial = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(P.SerialKernel)));
        if (SearchesDependOnPending(o))
            loads.Add(() => KernelLoadBatch.Once(ref _pendingLoad, a,
                async () => _pendingStart = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(P.PendingStartKernel),
                async () => _pending = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(P.PendingKernel)));
        return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    /// <summary>Own limits that let a search go on behind a match that ends one (see <see cref="P.PendingKernel"/>).</summary>
    private static bool SearchesDependOnPending(DeflateEncodeOptions o)
        => o.Level >= 4 && o.Strategy is not (DeflateStrategy.HuffmanOnly or DeflateStrategy.Rle) && o.SearchLimits is { } t && t.Lazy > Math.Max(3, t.Nice);

    // ------------------------------------------------------------------
    // The call
    // ------------------------------------------------------------------

    /// <summary>The most bytes <paramref name="length"/> bytes can become with these options (zlib's deflateBound); the output must have room for them.</summary>
    public static long GetMaxCompressedSize(long length, DeflateEncodeOptions? options = null)
    {
        options ??= new DeflateEncodeOptions();
        options.Validate();
        long withCodes = length + (length >> 3) + (length >> 8) + (length >> 9) + 4;
        long stored = length + (length >> 5) + (length >> 7) + (length >> 11) + 7;
        return options.BuildHeader().Length + Math.Max(withCodes, stored) + options.TrailerBytes;
    }

    /// <summary>
    /// Compresses the first <paramref name="length"/> bytes of <paramref name="data"/>, on the accelerator, into <paramref name="output"/> (at least <see cref="GetMaxCompressedSize"/>
    /// bytes). Returns the bytes written.
    /// </summary>
    public Task<int> EncodeAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, DeflateEncodeOptions? options = null)
        => EncodeAtAsync(data, length, output, 0, options ?? new DeflateEncodeOptions());

    /// <summary>As the overload, but the output begins at <paramref name="outputAt"/>, which need not be where a view may begin.</summary>
    internal async Task<int> EncodeAtAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, int outputAt, DeflateEncodeOptions o)
    {
        if (length < 0 || length > data.Length) throw new ArgumentOutOfRangeException(nameof(length));
        long most = GetMaxCompressedSize(length, o);
        if (most > int.MaxValue - (1 << 20)) throw new ArgumentOutOfRangeException(nameof(length), "The data are too large for one call.");
        if (output.Length - outputAt < most) throw new ArgumentException($"The output needs room for {most} bytes.", nameof(output));
        await EnsureKernelsAsync(o);

        // The input, behind the part of the dictionary that is still in the window
        ReadOnlyMemory<byte> dictionary = o.Dictionary ?? System.Array.Empty<byte>();
        int window = 1 << o.EffectiveWindowBits;
        if (dictionary.Length > window) dictionary = dictionary[^window..];
        int start = dictionary.Length, end = start + length;
        ArrayView<byte> input = data;
        if (start > 0 || length == 0)
        {
            _joined.Ensure(Math.Max(4, end));
            if (start > 0) DeviceTransfer.Upload(_joined.View.SubView(0, start), dictionary.Span);
            if (length > 0) _copy(length, data, _joined.View, start);
            input = _joined.View;
        }

        bool lazy = o.Level >= 4 && o.Strategy is not (DeflateStrategy.HuffmanOnly or DeflateStrategy.Rle);
        var limits = o.SearchLimits ?? DeflateEncodeOptions.LimitsOf(o.Level);
        int chain = limits.Chain, good = limits.Good;
        if (good <= 2)
        {
            // even a search with nothing pending is a short one
            chain >>= 2;
            good = int.MaxValue;
        }
        byte[] header = o.BuildHeader();
        var m = new int[M.Size];
        m[M.Start] = start;
        m[M.End] = end;
        m[M.WindowSize] = window;
        m[M.HashBits] = o.MemoryLevel + 7;
        m[M.Chain] = chain;
        m[M.ShortChain] = lazy ? chain >> 2 : chain;
        // any match at all is one of 3 bytes
        m[M.Nice] = Math.Max(3, limits.Nice);
        m[M.Good] = good;
        m[M.Lazy] = lazy ? limits.Lazy : 0;
        m[M.Filtered] = lazy && o.Strategy == DeflateStrategy.Filtered ? 1 : 0;
        m[M.DropFar] = lazy ? 1 : 0;
        // zlib searches only while the pending length, at least 2, is below the lazy limit
        m[M.NoMatches] = lazy && limits.Lazy <= 2 ? 1 : 0;
        m[M.SymbolsPerBlock] = o.SymbolsPerBlock;
        m[M.FixedCodes] = o.Strategy == DeflateStrategy.Fixed ? 1 : 0;
        m[M.FillBelow] = o.Strategy == DeflateStrategy.HuffmanOnly ? 1 : o.Strategy == DeflateStrategy.Rle ? K.MaxMatch + 1 : K.MinLookahead;
        m[M.Late] = lazy ? 1 : 0;
        m[M.InsertLimit] = !lazy && o.Strategy is not (DeflateStrategy.HuffmanOnly or DeflateStrategy.Rle) ? Math.Max(1, limits.Lazy) : 0;
        m[M.Container] = (int)o.Container;
        m[M.Position] = start;
        m[M.OutPosition] = outputAt + header.Length;
        _meta.Ensure(M.Size);
        _meta.View.SubView(0, M.Size).CopyFromCPU(ref m[0], M.Size);
        if (header.Length > 0)
        {
            _header.Ensure(header.Length);
            DeviceTransfer.Upload(_header.View.SubView(0, header.Length), header);
            _copy(header.Length, _header.View, output, outputAt);
        }

        await _checksums.RunAsync(o.Container, input, start, length, _meta.View, M.Checksum);
        if (o.Level == 0) await StoreAsync(input, length, output);
        else await CompressAsync(input, start, end, output, o, lazy, chain);
        _finish(1, output, _meta.View);
        await _accelerator.SynchronizeAsync();
        return (await _meta.View.SubView(M.Total, 1).CopyToHostAsync())[0] - outputAt;
    }

    /// <summary>Level 0: blocks of 65535 bytes, as zlib writes them when it gets all the input and room for all the output at once.</summary>
    private async Task StoreAsync(ArrayView<byte> input, int length, ArrayView<byte> output)
    {
        const int bytesPerLaunch = 1 << 24;
        int blocks = Math.Max(1, (int)(((long)length + B.StoredBytes - 1) / B.StoredBytes));
        _storedHeader(blocks, output, _meta.View, blocks);
        for (int at = 0; at < length; at += bytesPerLaunch)
        {
            _storedData(Math.Min(bytesPerLaunch, length - at), input, output, _meta.View, at);
            await _pacer.LaunchedAsync();
        }
        _skip(1, _meta.View, length + 5 * blocks);
    }

    /// <summary>What the kernels of a wave need to know: its first position and the one behind it, and the range of the parse.</summary>
    private readonly record struct Wave(int First, int Stop, int From, int To)
    {
        public int Positions => Stop - First;
        public int Segments => (Positions + K.Segment - 1) / K.Segment;
        public int Chunks => To > From ? (To - From + P.Chunk - 1) / P.Chunk : 0;
    }

    private async Task CompressAsync(ArrayView<byte> input, int start, int end, ArrayView<byte> output, DeflateEncodeOptions o, bool lazy, int chain)
    {
        Rounds = SerialLaunches = 0;
        bool literals = o.Strategy == DeflateStrategy.HuffmanOnly, runs = o.Strategy == DeflateStrategy.Rle;
        bool hashed = !literals && !runs;
        // the dictionary is in the chains, but not in the parse
        int first = hashed ? 0 : start;
        int positions = (int)Math.Min(_segments, ((long)end - first + K.Segment - 1) / K.Segment);
        positions = Math.Max(1, positions) * K.Segment;
        int full = o.SymbolsPerBlock, hashes = 1 << (o.MemoryLevel + 7);
        int maxBlocks = positions / full + 2;
        int batch = Math.Min(_batch, maxBlocks);
        _symbols.Ensure(full + positions + 1);
        _otherSymbols.Ensure(full + positions + 1);
        _bounds.Ensure(2 * maxBlocks + 2);
        _blocks.Ensure((long)batch * B.BlockInts);
        _words.Ensure(WordsOf(batch, positions, full, full));
        if (!literals)
        {
            int chunks = positions / P.Chunk + 1;
            _matches.Ensure(2 * positions + 2);
            _ring.Ensure((long)chunks * P.RingInts);
            _entries.Ensure((chunks + 1) * P.EntryInts);
        }
        if (hashed)
        {
            int segments = positions / K.Segment;
            _heads.Ensure((long)(segments + 1) * hashes);
            _prev.Ensure(positions + K.Segment + P.FlagsBehind);
            _inserted.Ensure(lazy ? 1 : positions + P.FlagsBehind);
            // before the first wave there is nothing
            _clearHeads(hashes, _heads.View, 0);
            if (!lazy)
            {
                _differs.Ensure(1);
                _table.Ensure(hashes);
            }
        }
        _firstBound(1, _bounds.View, _meta.View);

        var symbols = _symbols;
        var others = _otherSymbols;
        int carried = 0;
        while (true)
        {
            int stop = (int)Math.Min((long)first + positions, end);
            bool last = stop == end;
            // The choice at a position needs the match behind it: with matches that may be passed over, a wave's parse ends one position before the wave.
            var wave = new Wave(first, stop, Math.Max(start, lazy && first > 0 ? first - 1 : first), lazy && !last ? stop - 1 : stop);
            int found;
            int lastSymbol = 0;
            if (literals)
            {
                found = wave.Positions;
                if (found > 0) _literals(found, input, symbols.View, _bounds.View, _meta.View, first, carried);
                await _pacer.LaunchedAsync();
            }
            else
            {
                if (runs) await SearchAsync(wave, wave.From - first, K.MaxMatch, (n, at) => _runs(n, input, _matches.View, _meta.View, first, at));
                else if (lazy)
                {
                    await MatchAsync(input, wave, 0, Math.Max(0, wave.From - first), chain, masked: false, hashes);
                    if (SearchesDependOnPending(o) && wave.Chunks > 0)
                    {
                        _pendingStart(1, _meta.View);
                        await SerialAsync(wave.To, () => _pending(1, input, _prev.View, _matches.View, _meta.View, wave.First, wave.To, SerialBudget));
                    }
                }
                else await RoundsAsync(input, wave, chain, hashes);
                int chunks = wave.Chunks;
                found = 0;
                lastSymbol = -1;
                if (chunks > 0)
                {
                    if (runs || lazy) ResolveFrom(wave, 0);
                    _walk(chunks, input, _matches.View, _entries.View, symbols.View, _bounds.View, _meta.View, first, wave.From, wave.To, carried);
                    _accept(1, _entries.View, symbols.View, _meta.View, chunks, carried);
                    await _accelerator.SynchronizeAsync();
                    var state = await _meta.View.SubView(M.Symbols, 2).CopyToHostAsync();
                    found = state[0];
                    lastSymbol = state[1];
                }
            }

            int total = carried + found;
            int blocks = total / full, count = blocks, lastBlock = -1;
            if (last)
            {
                // The last block has what is left, even if that is nothing. Only a literal that zlib writes behind its loop does not end a full block before it.
                bool ended = lazy && blocks > 0 && blocks * full == total && lastSymbol is >= 0 and < 256;
                if (!ended) count++;
                lastBlock = count - 1;
            }
            await BlocksAsync(input, symbols.View, output, total, count, lastBlock, wave.Positions, carried, full, batch);
            if (last) break;

            int rest = total - blocks * full;
            _carryBound(1, _bounds.View, blocks);
            if (rest > 0) _carrySymbols(rest, symbols.View, others.View, blocks * full);
            if (hashed) _carry(Math.Max(K.Segment, hashes), _prev.View, _heads.View, _matches.View, _inserted.View, _meta.View, positions);
            await _pacer.LaunchedAsync();
            (symbols, others) = (others, symbols);
            carried = rest;
            first = stop;
        }
    }

    /// <summary>Calls <paramref name="launch"/> for all positions of the wave from <paramref name="from"/> on, as many at once as may take <paramref name="steps"/> steps each.</summary>
    private async Task SearchAsync(Wave wave, int from, int steps, Action<int, int> launch)
    {
        int n = Math.Max(1024, _steps / steps);
        for (int at = from; at < wave.Positions; at += n)
        {
            launch(Math.Min(n, wave.Positions - at), at);
            await _pacer.LaunchedAsync();
        }
    }

    /// <summary>The chains from <paramref name="segment"/> on, and the matches from position <paramref name="from"/> of the wave on.</summary>
    private async Task MatchAsync(ArrayView<byte> input, Wave wave, int segment, int from, int chain, bool masked, int hashes)
    {
        int segments = wave.Segments - segment;
        if (segments > 0)
        {
            _clearHeads(segments * hashes, _heads.View, (segment + 1) * hashes);
            _chains(new KernelConfig(segments, _chainLanes), input, _prev.View, _heads.View, _inserted.View, _meta.View, wave.First, segment, masked ? 1 : 0);
            _link(wave.Positions - segment * K.Segment, input, _prev.View, _heads.View, _meta.View, wave.First, segment * K.Segment);
            await _pacer.LaunchedAsync();
        }
        // 0 is no limit, and a quarter of fewer than 4 steps is 0 as well: such a search goes as far as the window
        int steps = chain == 0 || (!masked && chain < 4) ? K.Segment : Math.Min(chain, K.Segment);
        await SearchAsync(wave, from, steps, (n, at) => _search(n, input, _prev.View, _matches.View, _meta.View, wave.First, at));
    }

    /// <summary>The parse of the chunks from <paramref name="chunk"/> on.</summary>
    private void ResolveFrom(Wave wave, int chunk)
    {
        _resolve(wave.Chunks - chunk, _matches.View, _ring.View, _meta.View, wave.First, wave.From, wave.To, chunk);
        _enter(1, _ring.View, _entries.View, _meta.View, wave.From, wave.To, chunk);
    }

    /// <summary>Levels 1 to 3: the parse, which decides what is in the chains (see <see cref="DeflateParseKernels"/>).</summary>
    private async Task RoundsAsync(ArrayView<byte> input, Wave wave, int chain, int hashes)
    {
        _assume(wave.Positions + P.FlagsBehind, _inserted.View, _meta.View, wave.First);
        if (wave.Chunks == 0)
        {
            // nothing to parse, but the dictionary's chains are for the next wave
            await MatchAsync(input, wave, 0, wave.Positions, chain, masked: true, hashes);
            return;
        }
        int known = wave.From, chunk = 0, segment = 0, slow = 0, stretch = FirstStretch;
        while (true)
        {
            Rounds++;
            await MatchAsync(input, wave, segment, known - wave.First, chain, masked: true, hashes);
            ResolveFrom(wave, chunk);
            _reset(1, _differs.View);
            _flags(wave.Chunks - chunk, _matches.View, _entries.View, _inserted.View, _differs.View, _meta.View, wave.First, wave.From, wave.To, chunk);
            await _accelerator.SynchronizeAsync();
            int differs = (await _differs.View.SubView(0, 1).CopyToHostAsync())[0];
            // what differs behind the parse is for the next wave
            if (differs >= wave.To) break;
            slow = differs - known < SlowRound ? slow + 1 : 0;
            known = differs;
            chunk = (known - wave.From) / P.Chunk;
            segment = (known - wave.First) / K.Segment;
            if (slow < SlowRounds) continue;

            // One thread goes on from where the parse enters the chunk; the next round confirms what it found.
            slow = 0;
            int from = wave.From + chunk * P.Chunk;
            int fromSegment = (from - wave.First) / K.Segment;
            int to = (int)Math.Min((long)from + stretch, wave.To);
            stretch = Math.Min(stretch * 2, 1 << 28);
            _serialTable(hashes, _heads.View, _table.View, _meta.View, wave.First, fromSegment);
            int entered = chunk;
            await SerialAsync(to, () => _serial(1, input, _prev.View, _table.View, _inserted.View, _entries.View, _meta.View, wave.First, entered, to, SerialBudget));
        }
    }

    /// <summary>Launches a kernel of one thread until its position is <paramref name="to"/>; launches behind that do nothing.</summary>
    private async Task SerialAsync(int to, Action launch)
    {
        int launches = 4, position;
        do
        {
            for (int i = 0; i < launches; i++)
            {
                SerialLaunches++;
                launch();
                await _pacer.LaunchedAsync();
            }
            launches = Math.Min(2 * launches, LaunchPacer.WaitEvery);
            await _accelerator.SynchronizeAsync();
            position = (await _meta.View.SubView(M.SerialPosition, 1).CopyToHostAsync())[0];
        }
        while (position < to);
    }

    /// <summary>
    /// Words that <paramref name="blocks"/> blocks of <paramref name="full"/> symbols fill at most: zlib writes no block that is longer than with the format's codes, with which a
    /// symbol takes 31 bits at most, and a byte less than 10.5. <paramref name="carried"/> symbols came from before the <paramref name="positions"/> of the wave.
    /// </summary>
    private static int WordsOf(int blocks, int positions, int carried, int full)
    {
        long bySymbols = (long)blocks * (31L * full + 64);
        long byBytes = (positions + 512L) * 21 / 2 + 31L * carried + 64L * blocks;
        return (int)((Math.Min(bySymbols, byBytes) + 7) / 32 + 2);
    }

    /// <summary>Codes and writes the wave's blocks.</summary>
    private async Task BlocksAsync(ArrayView<byte> input, ArrayView<int> symbols, ArrayView<byte> output, int total, int count, int lastBlock, int positions, int carried, int full, int batch)
    {
        for (int at = 0; at < count; at += batch)
        {
            int n = Math.Min(batch, count - at);
            int words = WordsOf(n, positions, carried, full);
            _count(new KernelConfig(n, _lanes), symbols, _blocks.View, _meta.View, at, total);
            _trees(n, _blocks.View, _bounds.View, _meta.View, at, lastBlock);
            _clearWords(words, _words.View);
            _place(1, _blocks.View, _words.View, _meta.View, n);
            _emit(new KernelConfig(n, _lanes), input, symbols, _blocks.View, _words.View, _meta.View, at, total);
            await _pacer.LaunchedAsync();
            _output(4 * words, _words.View, output, _meta.View);
            _advance(1, _words.View, _meta.View);
            await _pacer.LaunchedAsync();
        }
    }

    // ------------------------------------------------------------------
    // Managed and typed arrays
    // ------------------------------------------------------------------

    /// <summary>Compresses managed bytes.</summary>
    public async Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> data, DeflateEncodeOptions? options = null)
    {
        _stageIn.Ensure(Math.Max(4, data.Length));
        if (data.Length > 0) DeviceTransfer.Upload(_stageIn.View.SubView(0, data.Length), data.Span);
        _stageOut.Ensure(GetMaxCompressedSize(data.Length, options));
        int n = await EncodeAsync(_stageIn.View, data.Length, _stageOut.View, options);
        return await DeviceTransfer.DownloadAsync(_stageOut.View, n);
    }

    /// <summary>Compresses a JS typed array (browser accelerators only).</summary>
    [SupportedOSPlatform("browser")]
    public async Task<Uint8Array> EncodeAsync(TypedArray data, DeflateEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(data);
        int length = checked((int)data.ByteLength);
        _stageIn.Ensure(Math.Max(4, length));
        if (length > 0) DeviceTransfer.Upload(_stageIn.View, data);
        _stageOut.Ensure(GetMaxCompressedSize(length, options));
        int n = await EncodeAsync(_stageIn.View, length, _stageOut.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageOut.View, n);
    }

    /// <summary>Releases the buffers.</summary>
    public void Dispose()
    {
        foreach (var b in new[] { _meta, _heads, _prev, _matches, _ring, _entries, _symbols, _otherSymbols, _bounds, _inserted, _differs, _table, _blocks }) b.Dispose();
        _words.Dispose();
        _checksums.Dispose();
        foreach (var b in new[] { _joined, _header, _stageIn, _stageOut }) b.Dispose();
    }
}

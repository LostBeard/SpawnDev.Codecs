// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The blocks of an LZ4 frame at every level, with blocks of every size, of their own or linked - all but what Lz4FrameCompressorGpu's own kernel does (the
// fast levels with blocks of 64 KB of their own). And blocks without a frame, of any length. Both with dictionaries. Byte-identical with liblz4 1.10.0.
//
// The input goes through in waves of whole blocks; one without a frame is a single block that goes on from wave to wave. For each wave:
//   levels 3 to 12        chains and repeats of all positions (Lz4RepeatKernels), then the matches, in rounds (Lz4ParseKernels)
//   levels 0 to 2         the matches with a table for each 64 KB, in rounds (Lz4TableKernels)
//   all                   sizes, places and bytes of the blocks (Lz4SequenceKernels)
// How many rounds a wave needs is up to the data, so the host launches some, and reads whether the last one still had something to do.
//
// What the kernels need of a dictionary (chains and repeats, or a table) is made once and kept until another dictionary comes, for the many small inputs that
// dictionaries are for.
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

    private Task? _sequenceLoad, _blockLoad, _plainLoad, _repeatLoad, _scanLoad, _scanDictionaryLoad, _chainLoad, _stepLoad, _stepDictionaryLoad, _tableLoad, _fastLoad, _fastDictionaryLoad,
        _middleLoad, _middleDictionaryLoad, _tableDictionaryLoad, _stopLoad, _keepTablesLoad, _checksumLoad;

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
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _layoutPlain = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int> _endPlain = null!;

    private Action<Index1D, ArrayView<int>, int> _clearHeads = null!, _clearTops = null!;
    private Action<KernelConfig, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _chains = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _link = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _scan = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _scanDictionary = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _join = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _reach = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _keepLinks = null!;
    private Action<Index1D, ArrayView<int>, int> _keepHeads = null!, _keepState = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _keepDictionary = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _loadDictionary = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _init = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _enter = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> _step = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>
        _stepDictionary = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _far = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _count = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _gather = null!;

    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _initTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clearTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _pass = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _enterTables = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _open = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _fast = null!, _middle = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _fastDictionary = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _middleDictionary = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>> _enterDictionary = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _dictionaryEntries = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _openDictionary = null!;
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
    // The dictionary: 64 KB that end with it, its links, runs and heads, its table, and settings of the kernels that make them. And what of it is there.
    private readonly StageBuffer<byte> _dictionary;
    private readonly StageBuffer<int> _dictionaryLinks, _dictionaryTable, _dictionaryMeta;
    private byte[]? _dictionaryBytes;
    private int _dictionaryLength, _tableOf;
    private bool _linksThere;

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
        _dictionary = new(accelerator);
        _dictionaryLinks = new(accelerator);
        _dictionaryTable = new(accelerator);
        _dictionaryMeta = new(accelerator);
    }

    /// <summary>Tests: rounds of the last call, and its waves that went through again because a block did not shrink.</summary>
    internal int Rounds { get; private set; }
    /// <inheritdoc cref="Rounds"/>
    internal int Passes { get; private set; }
    /// <summary>Tests: another number of steps a launch.</summary>
    internal int? Budget { get; set; }

    /// <summary>True if this class writes the blocks, and not the kernel that <see cref="Lz4FrameCompressorGpu"/> has for blocks of 64 KB at the fast levels.</summary>
    public static bool Writes(Lz4FrameOptions options, int length)
        => options.Level > 1 || !options.Dictionary.IsEmpty || options.BlockSizeId(length) != (int)Lz4BlockSize.Max64KB || (options.LinkedBlocks && length > 1 << 16);

    /// <summary>Bytes of a wave of blocks of so many bytes. A block without a frame is cut where matches that reach back at most 64 KB need only the wave before.</summary>
    private int WaveOf(int block, bool plain) => plain ? Math.Max(1, _wave / L.Segment) * L.Segment : Math.Max(1, _wave / block) * block;

    /// <summary>Positions of a wave with links and repeats, if so many bytes are left: some of the next wave's too if a block goes on there.</summary>
    private static int Positions(int left, int wave, bool plain) => (int)Math.Min(left, (long)wave + (plain ? P.Beyond : 0));

    private static bool NeedsLinks(Lz4FrameOptions o, bool plain) => !o.Dictionary.IsEmpty && (o.Level > 2 || (o.Level == 2 && !plain));

    private static bool NeedsTable(Lz4FrameOptions o, bool plain) => !o.Dictionary.IsEmpty && (o.Level < 2 || (o.Level == 2 && plain));

    /// <summary>The settings that the kernels read, into <paramref name="meta"/>, with a frame's or, if <paramref name="plain"/>, those of one block without a frame.</summary>
    public void Describe(int[] meta, Lz4FrameOptions o, int length, bool plain)
    {
        int id = o.BlockSizeId(length);
        int level = o.Level;
        meta[M.Length] = length;
        meta[M.Until] = length;
        meta[M.Acceleration] = o.Acceleration;
        meta[M.BlockId] = id;
        meta[M.BlockShift] = plain ? Lz4FrameOptions.PlainShift : 8 + 2 * id;
        meta[M.Plain] = plain ? 1 : 0;
        meta[M.Linked] = !plain && o.LinkedBlocks && length > 1 << (8 + 2 * id) ? 1 : 0;
        meta[M.Dictionary] = Math.Min(o.Dictionary.Length, L.Segment);
        meta[M.Context] = plain ? 0 : 1;
        meta[M.DictionaryHeads] = L.Segment + Positions(length, WaveOf(1 << meta[M.BlockShift], plain), plain);
        meta[M.Far] = meta[M.DictionaryHeads] + (1 << L.HashBits);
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
    public Task EnsureKernelsAsync(Lz4FrameOptions o, bool plain)
    {
        var a = _accelerator;
        bool dictionary = !o.Dictionary.IsEmpty;
        var loads = new List<Func<Task>>
        {
            () => KernelLoadBatch.Once(ref _sequenceLoad, a,
                async () => _sum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Q.SumKernel),
                async () => _sizes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.SizesKernel),
                async () => _sumSizes = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Q.SumSizesKernel),
                async () => _places = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.PlacesKernel),
                async () => _blockSizes = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Q.BlocksKernel),
                async () => _tokens = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(Q.TokensKernel),
                async () => _literals = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int>(Q.LiteralsKernel)),
        };
        if (plain)
            loads.Add(() => KernelLoadBatch.Once(ref _plainLoad, a,
                async () => _layoutPlain = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.LayoutPlainKernel),
                async () => _endPlain = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int>(Q.EndPlainKernel),
                async () => _keepState = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(P.KeepKernel),
                async () => _far = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(P.FarKernel)));
        else
            loads.Add(() => KernelLoadBatch.Once(ref _blockLoad, a,
                async () => _check = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Q.CheckKernel),
                async () => _layout = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Q.LayoutKernel),
                async () => _headers = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(Q.HeadersKernel)));
        if (o.BlockChecksum)
            loads.Add(() => KernelLoadBatch.Once(ref _checksumLoad, a,
                async () => _checksum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int, int>(Q.ChecksumKernel)));
        bool links = NeedsLinks(o, plain);
        if (o.Level >= 3 || links)
            loads.Add(() => KernelLoadBatch.Once(ref _repeatLoad, a,
                async () => _clearHeads = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(L.ClearHeadsKernel),
                async () => _chains = await a.LoadStreamKernelAsync<ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ChainsKernel),
                async () => _link = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.LinkKernel),
                async () => _join = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(L.JoinKernel),
                async () => _reach = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ReachKernel),
                async () => _keepLinks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(L.KeepKernel),
                async () => _keepHeads = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(L.KeepHeadsKernel)));
        // without a dictionary: the data's, and the dictionary's own
        if (o.Level >= 3 || links)
            loads.Add(() => KernelLoadBatch.Once(ref _scanLoad, a,
                async () => _scan = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ScanKernel)));
        if (links)
            loads.Add(() => KernelLoadBatch.Once(ref _scanDictionaryLoad, a,
                async () => _keepDictionary = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(L.KeepDictionaryKernel),
                async () => _loadDictionary = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.LoadDictionaryKernel),
                async () => _scanDictionary = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(L.ScanDictionaryKernel)));
        if (o.Level >= 3)
        {
            loads.Add(() => KernelLoadBatch.Once(ref _chainLoad, a,
                async () => _clearTops = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(P.ClearKernel),
                async () => _init = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(P.InitKernel),
                async () => _enter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(P.EnterKernel),
                async () => _count = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(P.CountKernel),
                async () => _gather = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(P.GatherKernel)));
            if (dictionary)
                loads.Add(() => KernelLoadBatch.Once(ref _stepDictionaryLoad, a,
                    async () => _stepDictionary = await a.LoadAutoGroupedStreamKernelAsync<
                        Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(
                        P.StepDictionaryKernel)));
            else
                loads.Add(() => KernelLoadBatch.Once(ref _stepLoad, a,
                    async () => _step = await a.LoadAutoGroupedStreamKernelAsync<
                        Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(P.StepKernel)));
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
        if (NeedsTable(o, plain))
            loads.Add(() => KernelLoadBatch.Once(ref _tableDictionaryLoad, a,
                async () => _enterDictionary = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>>(T.DictionaryKernel),
                async () => _dictionaryEntries = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(T.DictionaryEntriesKernel),
                async () => _openDictionary = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(T.OpenDictionaryKernel)));
        if (o.Level == 2 && dictionary)
            loads.Add(() => KernelLoadBatch.Once(ref _middleDictionaryLoad, a,
                async () => _middleDictionary = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.MiddleDictionaryKernel)));
        else if (dictionary)
            loads.Add(() => KernelLoadBatch.Once(ref _fastDictionaryLoad, a,
                async () => _fastDictionary = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.FastDictionaryKernel)));
        else if (o.Level == 2)
            loads.Add(() => KernelLoadBatch.Once(ref _middleLoad, a,
                async () => _middle = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.MiddleKernel)));
        else
            loads.Add(() => KernelLoadBatch.Once(ref _fastLoad, a,
                async () => _fast = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(T.FastKernel)));
        if (o.LinkedBlocks)
            loads.Add(() => KernelLoadBatch.Once(ref _stopLoad, a,
                async () => _stop = await a.LoadAutoGroupedStreamKernelAsync<
                    Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(T.StopKernel)));
        if (o.LinkedBlocks || plain)
            loads.Add(() => KernelLoadBatch.Once(ref _keepTablesLoad, a,
                async () => _keepTables = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(T.KeepKernel)));
        return KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    /// <summary>
    /// Writes the blocks of the first <paramref name="length"/> bytes of <paramref name="data"/> (at least one) behind the position in <paramref name="meta"/>, which the settings are in
    /// (<paramref name="settings"/> is the host's copy, from <see cref="Describe"/>), and moves that position.
    /// </summary>
    public async Task EncodeAsync(ArrayView1D<byte, Stride1D.Dense> data, int length, ArrayView1D<byte, Stride1D.Dense> output, ArrayView1D<int, Stride1D.Dense> meta, int[] settings,
        Lz4FrameOptions options)
    {
        int block = 1 << settings[M.BlockShift], segment = 1 << settings[M.SegmentShift];
        bool plain = settings[M.Plain] != 0, dictionary = settings[M.Dictionary] != 0;
        bool links = NeedsLinks(options, plain), table = NeedsTable(options, plain);
        int wave = WaveOf(block, plain);
        int most = Math.Min(length, wave);
        int segments = (most + segment - 1) / segment, blocks = (most + block - 1) / block;
        bool chains = options.Level >= 3, optimal = options.Level >= 10, linked = settings[M.Linked] != 0;
        _signals.Ensure(M.SignalInts);
        _firsts.Ensure(segments + 1);
        _stops.Ensure(blocks);
        // no two sequences start within four bytes; the last ones of a wave may start behind it if its block goes on there
        int sequences = most / 4 + 2 + (plain ? P.OptimalOverhang : 0);
        _sequences.Ensure((long)sequences * Q.SequenceInts);
        _sums.Ensure(sequences / Q.Chunk + 2);
        _blocks.Ensure((long)blocks * Q.BlockInts);
        if (options.BlockChecksum) _checksums.Ensure((long)blocks * Xxh32Gpu.StateInts);
        if (chains || links)
        {
            // the dictionary's own chains, of 64 KB, are made in the same place
            int positions = Math.Max(chains ? Positions(length, wave, plain) : 0, links ? L.Segment : 0);
            int groups = (positions + L.Segment - 1) / L.Segment;
            // a block that goes on behind its first wave also has the table of the repeats there
            bool far = chains && plain && length > wave;
            _links.Ensure((long)L.Segment + positions + (links || far ? 1 << L.HashBits : 0) + (far ? M.MaxDistance + 1 : 0));
            if (far) _links.View.SubView(settings[M.Far], M.MaxDistance + 1).MemSetToZero();
            _runs.Ensure((long)L.Segment + positions);
            _heads.Ensure((groups + 1L) << L.HashBits);
            _edges.Ensure(((positions + L.Chunk - 1) / L.Chunk + 2L) * L.EdgeInts);
        }
        if (chains)
        {
            _tops.Ensure(most);
            _slots.Ensure(2L * segments * settings[M.SlotsPerSegment]);
            _prices.Ensure(optimal ? (long)segments * P.PriceInts : 1);
            _state.Ensure((segments + 1L) * P.StateInts);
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
        if (dictionary) await DictionaryAsync(options.Dictionary, links, table ? settings : null);
        if (chains)
        {
            if (links) _loadDictionary(L.Segment, _dictionaryLinks.View, _links.View, _runs.View, _heads.View, settings[M.DictionaryHeads]);
            else _clearHeads(1 << L.HashBits, _heads.View, 0);
        }
        // the rounds are counted through the whole call: a signal of an earlier one never looks like a new one
        _signals.View.SubView(0, M.SignalInts).CopyFromCPU(new int[M.SignalInts]);
        Rounds = 0;
        Passes = 0;
        // Behind a block that does not shrink liblz4 forgets that it was to favour decompression speed. With a dictionary it does so at once, if the first block is not a small one.
        int favorUntil = optimal && options.FavorDecompressionSpeed && (plain || !dictionary || length <= M.SmallBlock) ? length : 0;
        int written = 0;
        for (int from = 0; from < length;)
        {
            int n = Math.Min(wave, length - from);
            int waveSegments = (n + segment - 1) / segment, waveBlocks = (n + block - 1) / block;
            bool more = from + n < length;
            int count;
            if (chains)
            {
                int positions = Positions(length - from, n, plain);
                int covered = more && plain ? from + positions : int.MaxValue;
                await ChainAsync(data, meta, from, positions, links);
                count = await ParseAsync(data, meta, from, n, 0, segment, waveSegments, waveBlocks, favorUntil, covered, settings[M.Far], links);
                if (!plain) await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                if (favorUntil > from && !linked && !plain)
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
                                count = await ParseAsync(data, meta, from, n, (until - from) / segment, segment, waveSegments, waveBlocks, favorUntil, covered, settings[M.Far], links);
                                await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                            }
                        }
                    }
                }
                // what comes before a block of its own is the dictionary, and stays there
                if (more && (linked || plain || !links))
                {
                    _keepLinks(L.Segment, _links.View, _runs.View, n);
                    _keepHeads(1 << L.HashBits, _heads.View, n / L.Segment);
                }
                if (more && plain) _keepState(P.KeptInts, _state.View, waveSegments);
            }
            else
            {
                int size = settings[M.TableSize], tableChunks = waveSegments * (size / T.Chunk);
                _initTables(waveSegments, _state.View, meta, from);
                _clearTables(tableChunks, _entering.View, _leaving.View, _state.View, meta, from);
                if (table && (from == 0 || !(linked || plain))) _openDictionary(tableChunks, _dictionaryTable.View, _entering.View, _leaving.View, meta, from);
                while (true)
                {
                    count = await TablesAsync(data, meta, from, waveSegments, waveBlocks, tableChunks, options.Level == 2, dictionary);
                    if (!plain) await SizesAsync(meta, from, waveSegments, waveBlocks, count);
                    if (!linked) break;
                    int pass = ++Passes;
                    _stop(waveBlocks, _state.View, _firsts.View, _stops.View, _signals.View, meta, from, waveSegments, pass);
                    if ((await ReadSignalsAsync())[M.Changed] != pass) break;
                }
                if (more && (linked || plain)) _keepTables(size, _leaving.View, _state.View, meta, waveSegments);
            }
            if (plain) written = await WritePlainAsync(data, length, output, meta, written, waveSegments, count, !more);
            else await WriteAsync(data, output, meta, from, n, waveSegments, waveBlocks, count, options.BlockChecksum ? block : 0);
            from += n;
        }
    }

    private async Task<int[]> ReadSignalsAsync()
    {
        await _accelerator.SynchronizeAsync();
        return await _signals.View.SubView(0, M.SignalInts).CopyToHostAsync();
    }

    /// <summary>
    /// The dictionary, if it is not the one of the call before, with what is needed of it: its <paramref name="links"/>, and its table for these settings if they are not null.
    /// </summary>
    private async Task DictionaryAsync(ReadOnlyMemory<byte> dictionary, bool links, int[]? table)
    {
        if (dictionary.Length > L.Segment) dictionary = dictionary[^L.Segment..];
        int length = dictionary.Length;
        if (_dictionaryBytes == null || length != _dictionaryLength || !dictionary.Span.SequenceEqual(_dictionaryBytes.AsSpan(L.Segment - length)))
        {
            _dictionaryBytes ??= new byte[L.Segment];
            _dictionaryLength = length;
            _linksThere = false;
            _tableOf = 0;
            Array.Clear(_dictionaryBytes);
            dictionary.Span.CopyTo(_dictionaryBytes.AsSpan(L.Segment - length));
            _dictionary.Ensure(L.Segment);
            await _accelerator.SynchronizeAsync();
            DeviceTransfer.Upload(_dictionary.View.SubView(0, L.Segment), _dictionaryBytes);
        }
        int size = table == null ? 0 : table[M.TableSize];
        if ((!links || _linksThere) && (table == null || size == _tableOf)) return;
        // for the kernels the dictionary is input of 64 KB that is in no chain up to where it begins
        var meta = new int[M.Size];
        if (table != null) Array.Copy(table, meta, meta.Length);
        meta[M.Length] = L.Segment;
        meta[M.First] = L.Segment - length;
        meta[M.BlockShift] = Lz4FrameOptions.PlainShift;
        meta[M.Dictionary] = 0;
        _dictionaryMeta.Ensure(M.Size);
        await _accelerator.SynchronizeAsync();
        if (links && !_linksThere)
        {
            _dictionaryMeta.View.SubView(0, M.Size).CopyFromCPU(meta);
            _dictionaryLinks.Ensure(L.DictionaryInts);
            _clearHeads(1 << L.HashBits, _heads.View, 0);
            await ChainAsync(_dictionary.View, _dictionaryMeta.View, 0, L.Segment, false);
            _keepDictionary(L.Segment, _links.View, _runs.View, _heads.View, _dictionaryLinks.View);
            await _pacer.LaunchedAsync();
            _linksThere = true;
            await _accelerator.SynchronizeAsync();
        }
        if (table != null && size != _tableOf)
        {
            meta[M.Dictionary] = length;
            _dictionaryMeta.View.SubView(0, M.Size).CopyFromCPU(meta);
            _dictionaryTable.Ensure(size);
            _dictionaryTable.View.MemSetToZero();
            _enterDictionary(L.Segment, _dictionary.View, _dictionaryTable.View, _dictionaryMeta.View);
            _dictionaryEntries(size, _dictionaryTable.View, _dictionaryMeta.View);
            await _pacer.LaunchedAsync();
            _tableOf = size;
            await _accelerator.SynchronizeAsync();
        }
    }

    /// <summary>Chains and repeats of the wave's positions.</summary>
    private async Task ChainAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int n, bool dictionary)
    {
        int groups = (n + L.Segment - 1) / L.Segment, chunks = (n + L.Chunk - 1) / L.Chunk;
        _clearHeads(groups << L.HashBits, _heads.View, 1 << L.HashBits);
        _chains(new KernelConfig(groups, _lanes), data, _links.View, _heads.View, meta, from);
        await _pacer.LaunchedAsync();
        _link(n, data, _links.View, _heads.View, meta, from);
        if (dictionary) _scanDictionary(chunks, data, _dictionary.View, _links.View, _runs.View, _edges.View, meta, from);
        else _scan(chunks, data, _links.View, _runs.View, _edges.View, meta, from);
        _join(1, _links.View, _runs.View, _edges.View, meta, from, chunks);
        _reach(chunks, _links.View, _runs.View, _edges.View, meta, from);
        await _pacer.LaunchedAsync();
    }

    /// <summary>Levels 3 to 12: the matches from segment <paramref name="first"/> on, and the list of all sequences of the wave. Returns their number.</summary>
    private async Task<int> ParseAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int n, int first, int segment, int segments, int blocks, int favorUntil,
        int covered, int farAt, bool dictionary)
    {
        int cleared = first * segment;
        _init(segments - first, _state.View, meta, from, first);
        _clearTops(n - cleared, _tops.View, cleared);
        int count = await RoundsAsync(() =>
        {
            _enter(segments, _state.View, _signals.View, meta, from, Rounds);
            if (dictionary)
                _stepDictionary(segments, data, _dictionary.View, _links.View, _runs.View, _tops.View, _slots.View, _prices.View, _state.View, meta, from, favorUntil, Budget ?? _budget, covered);
            else _step(segments, data, _links.View, _runs.View, _tops.View, _slots.View, _prices.View, _state.View, meta, from, favorUntil, Budget ?? _budget, covered);
            if (covered != int.MaxValue) _far(segments, _state.View, _links.View, farAt);
        }, () => _count(segments, _slots.View, _firsts.View, meta), segments, blocks);
        _gather(segments, _slots.View, _firsts.View, _sequences.View, meta, from);
        return count;
    }

    /// <summary>Levels 0 to 2: the matches, and the list of all sequences of the wave. Returns their number.</summary>
    private async Task<int> TablesAsync(ArrayView<byte> data, ArrayView<int> meta, int from, int segments, int blocks, int tableChunks, bool middle, bool dictionary)
    {
        var step = middle ? _middle : _fast;
        // a block without a frame has a table instead of the dictionary's chains, but the kernel wants a buffer for them
        if (dictionary && middle) _dictionaryLinks.Ensure(1);
        int count = await RoundsAsync(() =>
        {
            _pass(tableChunks, _entering.View, _leaving.View, _state.View, _differs.View, meta, from);
            _enterTables(segments, _state.View, _differs.View, _signals.View, meta, from, Rounds);
            _open(tableChunks, _entering.View, _leaving.View, _state.View, meta);
            int steps = Budget ?? _budget;
            if (!dictionary) step(segments, data, _leaving.View, _lists.View, _state.View, meta, from, steps);
            else if (middle) _middleDictionary(segments, data, _dictionary.View, _dictionaryLinks.View, _leaving.View, _lists.View, _state.View, meta, from, steps);
            else _fastDictionary(segments, data, _dictionary.View, _leaving.View, _lists.View, _state.View, meta, from, steps);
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

    /// <summary>
    /// The part of a block without a frame that this wave's sequences cover, from <paramref name="written"/> on; with the last wave also the literals behind them. Returns how far that goes.
    /// </summary>
    private async Task<int> WritePlainAsync(ArrayView<byte> data, int length, ArrayView<byte> output, ArrayView<int> meta, int written, int segments, int count, bool last)
    {
        int chunks = (count + Q.Chunk - 1) / Q.Chunk;
        if (count > 0) _sizes(chunks, _sequences.View, _sums.View, meta, count);
        _sumSizes(1, _sequences.View, _sums.View, chunks, count);
        if (count > 0) _places(chunks, _sequences.View, _sums.View, meta, count);
        _blockSizes(1, _sequences.View, _firsts.View, _stops.View, _blocks.View, _signals.View, meta, written, segments);
        _layoutPlain(1, _blocks.View, meta, _signals.View, last ? 1 : 0);
        await _pacer.LaunchedAsync();
        int to = (await ReadSignalsAsync())[M.WrittenTo], bytes = (last ? length : to) - written;
        if (count > 0) _tokens(count, _sequences.View, _firsts.View, _blocks.View, output, meta, written);
        if (bytes > 0) _literals((bytes + Q.Chunk - 1) / Q.Chunk, data, _sequences.View, _firsts.View, _blocks.View, output, meta, written, segments);
        if (last)
        {
            int literals = length - to;
            _endPlain(1 + (literals >= 15 ? 1 + (literals - 15) / 255 : 0), _blocks.View, output, literals);
        }
        await _pacer.LaunchedAsync();
        return to;
    }

    public void Dispose()
    {
        _dictionary.Dispose();
        foreach (var b in new[]
        {
            _state, _signals, _firsts, _stops, _sequences, _sums, _blocks, _checksums, _links, _runs, _heads, _edges, _tops, _slots, _prices, _entering, _leaving, _lists, _differs,
            _dictionaryLinks, _dictionaryTable, _dictionaryMeta,
        }) b.Dispose();
    }
}

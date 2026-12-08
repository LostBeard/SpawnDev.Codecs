// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// libwebp 1.6.0's VP8L encoder (BSD, see NOTICE.md: src/enc/vp8l_enc.c VP8LEncodeStream, EncoderAnalyze, EncodeStreamHook,
// EncodeImageInternal, EncodeImageNoHuffman, EncodePalette, ApplyPredictFilter, ApplyCrossColorFilter; src/enc/alpha_enc.c
// EncodeAlpha, ApplyFiltersAndEncode, EncodeAlphaInternal, EncodeLossless) composed from the accelerator stages in this
// folder, byte-identical with libwebp (vp8l-gpu-check encode / encode-fixtures / encode-alph gates).
//
// STATE (2026-12-08): moved here from the DemoConsole composition harness. Most of libwebp's decisions are already on the
// device (GetBackwardReferences, clustering's entropy-combine branch, the best-of writers); the rest are still read back
// (the cache bits for the histogram-image trials, the cluster count, the histogram image's size / bits, the crunch
// configs, the transforms' chosen bits, ALPH's filter trials), to become device mechanisms before this replaces the
// current coder (Plans/PLAN-Image-Codecs.md, "LIBRARY ENCODER DESIGN"). Internal until then.

using ILGPU;
using ILGPU.Runtime;
using Buf = ILGPU.Runtime.MemoryBuffer1D<int, ILGPU.Stride1D.Dense>;

namespace SpawnDev.Codecs.Images.WebP.Lossless;

/// <summary>
/// libwebp's VP8L encoder on the accelerator (stills and ALPH planes). Formerly the COMPOSITION harness of the port: libwebp's VP8LEncodeStream (the reference's
/// Vp8lEncoderReference, statement for statement in its control flow) with every data step done by the accelerator
/// stages (Images/WebP/Lossless/Vp8l*Gpu), the harness reading back the decisions libwebp branches on (sizes, chosen
/// modes, bits, byte counts). A TEST TOOL: it proves the verified stages compose to libwebp's bytes before the library's
/// device-driven encoder (one readback a frame) is built on the same stages. Not shipped.
/// </summary>
internal sealed class Vp8lEncoderGpu : IDisposable
{
    private const int kDirect = 0, kSpatial = 1, kSubGreen = 2, kSpatialSubGreen = 3, kPalette = 4, kPaletteAndSpatial = 5, kNumEntropyIx = 6;
    private const int kSortedDefault = 0, kMinimizeDelta = 1, kModifiedZeng = 2, kUnusedPalette = 3, kPaletteSortingNum = 4;
    private const int kLZ77Standard = 1, kLZ77RLE = 2, kLZ77Box = 4;
    private const int kEncoderNone = 0, kEncoderARGB = 1, kEncoderNearLossless = 2, kEncoderPalette = 3;
    private const int MaxColorCacheBits = 10, MaxPaletteSize = 256, MaxTransformBits = 9, MaxHuffmanBits = 9;
    private const int MaxPredictorImageSize = 1 << 14;

    private readonly Accelerator _acc;
    private readonly Buf _dummy;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _tables;
    private readonly List<IDisposable> _arena = new();

    // ------------------------------------------------------------------ stage timing (VP8L_TIMING=1: synchronize around each stage)
    /// <summary>Times every stage (synchronizing around each): for profiling, off by default.</summary>
    public static bool Timing { get; set; }
    public static readonly Dictionary<string, (double Ms, int Calls)> Profile = new();
    private readonly System.Diagnostics.Stopwatch _sw = System.Diagnostics.Stopwatch.StartNew();
    private string? _stage;
    private double _stageStart;

    /// <summary>Times a stage (nested stages count only in the outermost).</summary>
    private T Stage<T>(string name, Func<T> f)
    {
        if (!Timing || _stage != null) return f();
        _acc.Synchronize();
        _stage = name;
        _stageStart = _sw.Elapsed.TotalMilliseconds;
        try { var r = f(); _acc.Synchronize(); return r; }
        finally
        {
            double ms = _sw.Elapsed.TotalMilliseconds - _stageStart;
            var e = Profile.GetValueOrDefault(name);
            Profile[name] = (e.Ms + ms, e.Calls + 1);
            _stage = null;
        }
    }

    private void Stage(string name, Action a) => Stage(name, () => { a(); return 0; });

    /// <summary>The profile as lines (the slowest stage first), empty when Timing was off.</summary>
    public static IEnumerable<string> ProfileLines()
    {
        if (Profile.Count == 0) yield break;
        double total = Profile.Values.Sum(v => v.Ms);
        foreach (var kv in Profile.OrderByDescending(k => k.Value.Ms))
            yield return $"  {kv.Key,-22} {kv.Value.Ms,10:F1} ms {100 * kv.Value.Ms / total,5:F1}%  {kv.Value.Calls,7} calls";
    }

    // ------------------------------------------------------------------ kernels
    private readonly Action<Index1D, ArrayView<int>> _hashInit;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _chainStart;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _chain;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _search;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _extend;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _lz77;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _rle;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _loc2d;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _boxCounts;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _boxWindow;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _box;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int> _storeRefs;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>> _estimate;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _cacheWalk;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _cachePick;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _localCache;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _tracePlane;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<long>> _traceInit;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>> _traceModel;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> _traceDp;
    private readonly Action<Index1D, ArrayView<int>, int> _traceBack;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _traceFollow;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clWalk;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _clClear;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _clAdd;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _clCost;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int> _clCopy;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int> _clBin;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _clBinStart;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int, int> _clCombine;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _clImageCost;
    private readonly Action<Index1D, ArrayView<int>, int, int> _clStochStart;
    private readonly Action<Index1D, ArrayView<int>, int, int> _clDecide;
    private readonly Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clStoch;
    private readonly Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _clGreedy;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _clRemapChoose;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _clRemapFix;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _huffman;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _codeDesc;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _clusterInfo;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _storeCodes;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _storeImage;
    private readonly Action<Index1D, ArrayView<int>> _storeImageStart;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _putBits;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _histoImage;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>> _optimizeSampling;
    private readonly Action<Index1D, ArrayView<int>, int, int, int, ArrayView<int>, ArrayView<int>> _colorPalette;
    private readonly Action<Index1D, int, ArrayView<int>, ArrayView<int>, ArrayView<int>> _paletteSort;
    private readonly Action<Index1D, ArrayView<int>> _idxMap;
    private readonly Action<Index1D, ArrayView<int>> _idxMapSorted;
    private readonly Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>> _cooc;
    private readonly Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>> _applyPalette;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _paletteDeltas;
    private readonly Action<Index1D, ArrayView<int>, int, int, int, ArrayView<int>> _anHisto;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _anChoose;
    private readonly Action<Index1D, ArrayView<int>> _subtractGreen;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _prSearchStart;
    private readonly Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int> _prSearch;
    private readonly Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prChoose;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prLow;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _prBits;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _prCopyStart;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _prCopy;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _prResiduals;
    private readonly Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _crossColor;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int> _nearLossless;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>> _widen;
    private readonly Action<Index1D, ArrayView<int>> _planStart;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _bwCopyWords;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _bwCopyState;
    private readonly Action<Index1D, ArrayView<int>> _bestStart;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _bestDecide;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _setHistoBits;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<long>, int, int, ArrayView<int>> _planDecide;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _planCopyIf;
    private readonly Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>> _planTrace;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>> _trialJob;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _putCacheHeader;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _putHistoHeader;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _histoSubJob;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _putBitsGated;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _noHuffInfo;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _subsampleJob;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _lengthJob;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _putBitsFrom;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _planChain;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<long>, int> _planTraceDecide;
    private readonly Action<Index1D, ArrayView<int>> _planBreak;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _planCacheBits;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _quantCount;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<double>, int, int> _quantize;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>> _quantRemap;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _filterToGreen;
    private readonly Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _filterBins;
    private readonly Action<Index1D, ArrayView<int>, int, ArrayView<int>> _filterPick;

    public Vp8lEncoderGpu(Accelerator acc) : this(acc, Vp8lTables.EntropyTables) { }

    public Vp8lEncoderGpu(Accelerator acc, long[] tables)
    {
        _acc = acc;
        _tables = acc.Allocate1D(tables);
        _dummy = acc.Allocate1D<int>(8);
        _hashInit = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lBackwardRefsGpu.HashInitKernel);
        _chainStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.ChainStartKernel);
        _chain = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ChainKernel);
        _search = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lBackwardRefsGpu.SearchKernel);
        _extend = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ExtendKernel);
        _lz77 = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.Lz77Kernel);
        _rle = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.RleKernel);
        _loc2d = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBackwardRefsGpu.Locality2DKernel);
        _boxCounts = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.CountsKernel);
        _boxWindow = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBoxGpu.WindowKernel);
        _box = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.BoxKernel);
        _storeRefs = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lEntropyGpu.StoreRefsKernel);
        _estimate = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>>(Vp8lEntropyGpu.EstimateBitsKernel);
        _cacheWalk = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.CacheWalkKernel);
        _cachePick = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lCacheGpu.PickKernel);
        _localCache = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.LocalCacheKernel);
        _tracePlane = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lTraceGpu.StoreRefsPlaneKernel);
        _traceInit = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.CostsInitKernel);
        _traceModel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.ModelKernel);
        _traceDp = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Vp8lTraceGpu.DistanceOnlyKernel);
        _traceBack = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(Vp8lTraceGpu.TraceBackKernel);
        _traceFollow = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lTraceGpu.FollowPathKernel);
        _clWalk = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.TileWalkKernel);
        _clClear = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ClearOrigKernel);
        _clAdd = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.TileAddKernel);
        _clCost = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.OrigCostKernel);
        _clCopy = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.CopyAnalyzeKernel);
        _clBin = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.AnalyzeEntropyBinKernel);
        _clBinStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.BinStartKernel);
        _clCombine = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lClusterGpu.CombineEntropyBinKernel);
        _clImageCost = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ImageCostKernel);
        _clStochStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.StochasticStartKernel);
        _clDecide = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.CombineDecideKernel);
        _clStoch = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.StochasticGroupKernel);
        _clGreedy = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.GreedyGroupKernel);
        _clRemapChoose = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapChooseKernel);
        _clRemapFix = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapFixKernel);
        _huffman = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lHuffmanGpu.CreateHuffmanTreeKernel);
        _codeDesc = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.CodeDescKernel);
        _clusterInfo = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.ClusterInfoKernel);
        _storeCodes = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lStoreGpu.StoreHuffmanCodesKernel);
        _storeImage = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lStoreGpu.StoreImageToBitMaskKernel);
        _storeImageStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lGlueGpu.StoreImageStartKernel);
        _putBits = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Vp8lGlueGpu.PutBitsKernel);
        _histoImage = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.HistoImageKernel);
        _optimizeSampling = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lAnalyzeGpu.OptimizeSamplingKernel);
        _colorPalette = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, int, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.ColorPaletteKernel);
        _paletteSort = acc.LoadAutoGroupedStreamKernel<Index1D, int, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.PaletteSortKernel);
        _idxMap = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lPaletteGpu.IdxMapKernel);
        _idxMapSorted = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lPaletteGpu.IdxMapSortedKernel);
        _cooc = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.CoOccurrenceKernel);
        _applyPalette = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.ApplyPaletteKernel);
        _paletteDeltas = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.PaletteDeltasKernel);
        _anHisto = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, int, ArrayView<int>>(Vp8lAnalyzeGpu.HistoKernel);
        _anChoose = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lAnalyzeGpu.ChooseKernel);
        _subtractGreen = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lAnalyzeGpu.SubtractGreenKernel);
        _prSearchStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.SearchStartKernel);
        _prSearch = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int>(Vp8lPredictorGpu.SearchGroupKernel);
        _prChoose = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.ChooseKernel);
        _prLow = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.LowEffortModesKernel);
        _prBits = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.BestBitsKernel);
        _prCopyStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.CopyStartKernel);
        _prResiduals = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPredictorGpu.ResidualsParallelKernel);
        _prCopy = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lPredictorGpu.CopyKernel);
        _crossColor = acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lCrossColorGpu.TransformGroupKernel);
        _nearLossless = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lNearLosslessGpu.PassKernel);
        _widen = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8lAlphaGpu.WidenKernel);
        _planStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lRefsPlanGpu.StartKernel);
        _bwCopyWords = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.BwCopyWordsKernel);
        _bwCopyState = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.BwCopyStateKernel);
        _bestStart = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lGlueGpu.BestStartKernel);
        _bestDecide = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.BestDecideKernel);
        _setHistoBits = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.SetHistoBitsKernel);
        _planDecide = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>, int, int, ArrayView<int>>(Vp8lRefsPlanGpu.DecideKernel);
        _planCopyIf = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.CopyIfKernel);
        _planTrace = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.TracePlanKernel);
        _trialJob = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lRefsPlanGpu.TrialJobKernel);
        _putCacheHeader = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.PutCacheHeaderKernel);
        _putHistoHeader = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.PutHistoHeaderKernel);
        _histoSubJob = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.HistoSubJobKernel);
        _putBitsGated = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lGlueGpu.PutBitsGatedKernel);
        _noHuffInfo = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.NoHuffInfoKernel);
        _subsampleJob = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.SubsampleJobKernel);
        _lengthJob = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.LengthJobKernel);
        _putBitsFrom = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lGlueGpu.PutBitsFromKernel);
        _planChain = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lRefsPlanGpu.TraceChainKernel);
        _planTraceDecide = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<long>, int>(Vp8lRefsPlanGpu.TraceDecideKernel);
        _planBreak = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>>(Vp8lRefsPlanGpu.BreakKernel);
        _planCacheBits = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.CacheBitsKernel);
        _quantCount = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantCountKernel);
        _quantize = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<double>, int, int>(Vp8lAlphaGpu.QuantizeKernel);
        _quantRemap = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantRemapKernel);
        _filterToGreen = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lAlphaGpu.FilterToGreenKernel);
        _filterBins = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Vp8lAlphaGpu.FilterBinsKernel);
        _filterPick = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int, ArrayView<int>>(Vp8lAlphaGpu.FilterPickKernel);
    }

    public void Dispose()
    {
        foreach (var d in _arena) d.Dispose();
        _arena.Clear();
        _tables.Dispose();
        _dummy.Dispose();
    }

    // ------------------------------------------------------------------ buffers

    private Buf Alloc(int n)
    {
        var b = _acc.Allocate1D<int>(Math.Max(1, n));
        b.MemSetToZero();
        _arena.Add(b);
        return b;
    }

    /// <summary>A picture buffer: n pixels and 8 zero ints after (FindMatchLength may look one past the end).</summary>
    private Buf AllocImage(int n) => Alloc(n + 8);

    private void FreeArena()
    {
        _acc.Synchronize();
        foreach (var d in _arena) d.Dispose();
        _arena.Clear();
    }

    private int Read(Buf b, int i)
    {
        _acc.Synchronize();
        return b.View.SubView(i, 1).GetAsArray1D()[0];
    }

    private void Write(Buf b, int i, params int[] v) => b.View.SubView(i, v.Length).CopyFromCPU(v);

    private static void Copy(Buf src, Buf dst, int n)
    {
        if (n <= 0) return;
        src.View.SubView(0, n).CopyTo(dst.View.SubView(0, n));
    }

    private static int Sub(int size, int bits) => Vp8lStoreGpu.SubSampleSize(size, bits);

    /// <summary>VP8LNearLosslessBits: 100 -> 0, 80..99 -> 1, ... 0..19 -> 5.</summary>
    private static int NearLosslessBits(int nearLosslessQuality) => 5 - nearLosslessQuality / 20;

    /// <summary>A job record (Vp8lJob) for a w x h image encode.</summary>
    private Buf MakeJob(int w, int h, int cacheBits = 0, int histoBits = 0, int bits = 0, int minBits = 0, int maxQuant = 1, int flags = 0)
    {
        var j = Alloc(Vp8lJob.Ints);
        Write(j, 0, w, h, cacheBits, histoBits, bits, minBits, maxQuant, flags);
        return j;
    }

    /// <summary>VP8LBitWriter: words (zero past the cursor) and the writer state.</summary>
    private sealed class Bw
    {
        public Buf Words = null!, State = null!;
    }

    private int _bwWords;

    private Bw NewBw()
    {
        var b = new Bw { Words = Alloc(_bwWords), State = Alloc(Vp8lStoreGpu.StateInts) };
        return b;
    }

    private void BwCloneFrom(Bw dst, Bw src)
    {
        Copy(src.Words, dst.Words, _bwWords);
        Copy(src.State, dst.State, Vp8lStoreGpu.StateInts);
    }

    private Bw BwSnapshot(Bw src)
    {
        var s = NewBw();
        BwCloneFrom(s, src);
        return s;
    }

    private static void BwSwap(Bw a, Bw b)
    {
        (a.Words, b.Words) = (b.Words, a.Words);
        (a.State, b.State) = (b.State, a.State);
    }

    private int BwNumBytes(Bw b) => (Read(b.State, Vp8lStoreGpu.SBitPos) + 7) >> 3;

    private void PutBits(Bw b, int value, int nBits) => _putBits(1, b.Words.View, b.State.View, value, nBits);

    private byte[] BwBytes(Bw b)
    {
        _acc.Synchronize();
        int bits = Read(b.State, Vp8lStoreGpu.SBitPos);
        var w = b.Words.View.SubView(0, (bits + 31) >> 5 is int nw && nw > 0 ? nw : 1).GetAsArray1D();
        var got = new byte[(bits + 7) >> 3];
        for (int i = 0; i < got.Length; i++) got[i] = (byte)(w[i >> 2] >> (8 * (i & 3)));
        return got;
    }

    /// <summary>A device-side best-of: the decision state (Vp8lGlueGpu.Best*).</summary>
    private Buf NewBest()
    {
        var b = Alloc(Vp8lGlueGpu.BestInts);
        _bestStart(1, b.View);
        return b;
    }

    /// <summary>dst = src on the device, when best[at] is set (BestOn: always).</summary>
    private void BwCopyDev(Bw src, Bw dst, Buf best, int at)
    {
        _bwCopyWords(_bwWords, src.Words.View, src.State.View, dst.Words.View, dst.State.View, best.View, at);
        _bwCopyState(Vp8lStoreGpu.StateInts, src.State.View, dst.State.View, best.View, at);
    }

    /// <summary>libwebp's "keep the trial if it is smaller" on the device: the decision, then the copy into best.</summary>
    private void KeepIfSmaller(Bw trial, Bw bestBw, Buf best)
    {
        _bestDecide(1, trial.State.View, best.View);
        BwCopyDev(trial, bestBw, best, Vp8lGlueGpu.BestFlag);
    }

    /// <summary>VP8LBackwardRefs: the count at [0], 3 ints a reference; Cap = the picture's pixel count (the most a list
    /// holds), the launch extent of the kernels that read the list (they guard on the count).</summary>
    private sealed class Refs
    {
        public Buf Buf = null!;
        public int Cap;
    }

    private Refs NewRefs(int pix) => new() { Buf = Alloc(Vp8lBackwardRefsGpu.RefsInts(pix)), Cap = pix };

    private static void RefsSwap(Refs a, Refs b)
    {
        (a.Buf, b.Buf) = (b.Buf, a.Buf);
    }

    private void RefsCloneFrom(Refs dst, Refs src)
    {
        Copy(src.Buf, dst.Buf, Vp8lBackwardRefsGpu.RefsInts(src.Cap));
    }

    // ------------------------------------------------------------------ backward references

    /// <summary>VP8LHashChainFill: the offset_length buffer.</summary>
    /// <summary>VP8LHashChainFill of the job's image (pix: the most pixels it can have).</summary>
    private Buf HashChainFill(Buf argb, Buf job, int pix, int quality, bool lowEffort)
    {
        return Stage("hash chain", () =>
        {
            int size = pix;   // the extent: the job's size is on the device (the kernels do nothing below 3 pixels)
            var ol = Alloc(size + 1);
            if (size <= 2) return ol;   // offset_length[0] = offset_length[size - 1] = 0
            var hash = Alloc(Vp8lBackwardRefsGpu.HashSize);
            var chain = Alloc(size + 1);
            var found = Alloc(size + 1);
            var st = Alloc(Vp8lBackwardRefsGpu.StateInts);
            _hashInit(Vp8lBackwardRefsGpu.HashSize, hash.View);
            _chainStart(1, argb.View, job.View, st.View);
            for (int k = 0; k <= size / 500 + 1; k++) _chain(1, argb.View, job.View, chain.View, hash.View, st.View, 500);
            _search(size - 2, argb.View, job.View, chain.View, found.View, quality, lowEffort ? 1 : 0);
            Write(st, 0, -1, 0, 0, 0);
            for (int k = 0; k <= size / 700 + 1; k++) _extend(1, argb.View, job.View, found.View, ol.View, st.View, 700);
            return ol;
        });
    }

    private void Lz77(Buf argb, Buf job, int pix, Buf ol, Refs dst)
    {
        Stage("lz77", () =>
        {
            var st = Alloc(Vp8lBackwardRefsGpu.StateInts);
            Write(st, 0, 0, 0, 0, -1);
            for (int k = 0; k <= pix / 300 + 1; k++) _lz77(1, argb.View, job.View, ol.View, dst.Buf.View, st.View, 300);
        });
    }

    private void Rle(Buf argb, Buf job, int pix, Refs dst)
    {
        Stage("rle", () =>
        {
            var st = Alloc(Vp8lBackwardRefsGpu.StateInts);
            for (int k = 0; k <= pix / 300 + 1; k++) _rle(1, argb.View, job.View, dst.Buf.View, st.View, 300);
        });
    }

    /// <summary>BackwardReferencesLz77Box: returns the box hash chain (offset_length) and the refs.</summary>
    private Buf Lz77Box(Buf argb, Buf job, int pix, Buf olBest, Refs dst)
    {
        return Stage("box", () =>
        {
            var counts = Alloc(pix);
            var win = Alloc(Vp8lBoxGpu.WindowInts);
            var boxOl = Alloc(pix + 1);
            var st = Alloc(4);
            Write(st, 0, int.MaxValue, 0, 0, 0);
            for (int k = 0; k <= pix / 400 + 1; k++) _boxCounts(1, argb.View, job.View, counts.View, st.View, 400);
            _boxWindow(1, job.View, win.View);
            Write(st, 0, 1, -1, -1, 0);
            for (int k = 0; k <= pix / 173 + 1; k++) _box(1, argb.View, job.View, olBest.View, counts.View, win.View, boxOl.View, st.View, 173);
            Lz77(argb, job, pix, boxOl, dst);
            return boxOl;
        });
    }

    private void Locality2D(Refs r, Buf job)
    {
        Stage("2d locality", () =>
        {
            _loc2d(r.Cap, r.Buf.View, job.View);
        });
    }

    /// <summary>HistogramCreate + VP8LHistogramEstimateBits.</summary>
    private ulong EstimateBits(Refs r, int cacheBits)
    {
        return Stage("estimate bits", () =>
        {
            var hb = Alloc(Vp8lEntropyGpu.HistoInts);
            Write(hb, Vp8lEntropyGpu.HPaletteCodeBits, cacheBits);
            _storeRefs(r.Cap, r.Buf.View, hb.View, 0);
            using var o = _acc.Allocate1D<long>(1);
            _estimate(1, _tables.View, hb.View, o.View);
            _acc.Synchronize();
            return (ulong)o.GetAsArray1D()[0];
        });
    }

    /// <summary>CalculateBestCacheSize.</summary>
    private int BestCacheSize(Buf argb, int quality, Refs r, int bestCacheBits)
    {
        return Stage("cache size", () =>
        {
            int bitsMax = (quality <= 25) ? 0 : bestCacheBits;
            if (bitsMax == 0) return 0;
            var histos = Alloc((bitsMax + 1) * Vp8lEntropyGpu.HistoInts);
            for (int i = 0; i <= bitsMax; i++) Write(histos, i * Vp8lEntropyGpu.HistoInts + Vp8lEntropyGpu.HPaletteCodeBits, i);
            var caches = Alloc(2 << bitsMax);
            var walk = Alloc(Vp8lCacheGpu.WalkInts * (bitsMax + 1));
            using var est = _acc.Allocate1D<long>(bitsMax + 1);
            var bits = Alloc(1);
            var job = MakeJob(0, 0, bitsMax);
            for (int k = 0; k <= r.Cap / 50; k++) _cacheWalk(bitsMax + 1, argb.View, r.Buf.View, job.View, histos.View, caches.View, walk.View, 50);
            _estimate(bitsMax + 1, _tables.View, histos.View, est.View);
            _cachePick(1, est.View, job.View, bits.View);
            return Read(bits, 0);
        });
    }

    private void LocalCache(Buf argb, Refs r, int cacheBits)
    {
        Stage("local cache", () =>
        {
            var cache = Alloc(1 << cacheBits);
            var st = Alloc(2);
            var bitsBuf = Alloc(1);
            Write(bitsBuf, 0, cacheBits);
            for (int k = 0; k <= r.Cap / 40; k++) _localCache(1, argb.View, r.Buf.View, bitsBuf.View, cache.View, st.View, 40);
        });
    }

    /// <summary>VP8LBackwardReferencesTraceBackwards: src refs to dst refs.</summary>
    private void TraceBackwards(Buf argb, int w, int pix, int cacheBits, Buf ol, Refs src, Refs dst)
    {
        Stage("trace backwards", () =>
        {
            var histo = Alloc(Vp8lEntropyGpu.HistoInts);
            Write(histo, Vp8lEntropyGpu.HPaletteCodeBits, cacheBits);
            var ib = Alloc(Vp8lTraceGpu.IntInts(pix));
            using var lb = _acc.Allocate1D<long>(Vp8lTraceGpu.LongInts(pix));
            var job = MakeJob(w, pix / w, cacheBits);
            _tracePlane(src.Cap, src.Buf.View, job.View, histo.View);
            _traceInit(pix, job.View, lb.View);
            _traceModel(1, _tables.View, histo.View, argb.View, job.View, ib.View, lb.View);
            for (int k = 0; k <= pix / 211; k++) _traceDp(1, argb.View, job.View, ol.View, ib.View, lb.View, 211);
            for (int k = 0; k <= pix / 300 + 1; k++) _traceBack(1, ib.View, 300);
            ib.View.SubView(Vp8lTraceGpu.Cc, 1024).MemSetToZero();
            for (int k = 0; k <= pix / 250 + 1; k++) _traceFollow(1, argb.View, job.View, ol.View, ib.View, dst.Buf.View, 250);
            _acc.Synchronize();
        });
    }

    /// <summary>HistogramCreate + VP8LHistogramEstimateBits with the cache bits from the device: the estimate stays there.</summary>
    private MemoryBuffer1D<long, Stride1D.Dense> EstimateBitsDev(Refs r, ArrayView<int> bits)
    {
        return Stage("estimate bits", () =>
        {
            var hb = Alloc(Vp8lEntropyGpu.HistoInts);
            _setHistoBits(1, hb.View, bits);
            _storeRefs(r.Cap, r.Buf.View, hb.View, 0);
            var o = _acc.Allocate1D<long>(1);
            _arena.Add(o);
            _estimate(1, _tables.View, hb.View, o.View);
            return o;
        });
    }

    /// <summary>CalculateBestCacheSize, the chosen bits left on the device (quality and the largest bits are the host's).</summary>
    private Buf BestCacheSizeDev(Buf argb, int quality, Refs r, int bestCacheBits)
    {
        return Stage("cache size", () =>
        {
            var bits = Alloc(1);
            int bitsMax = (quality <= 25) ? 0 : bestCacheBits;
            if (bitsMax == 0) return bits;   // 0
            var histos = Alloc((bitsMax + 1) * Vp8lEntropyGpu.HistoInts);
            for (int i = 0; i <= bitsMax; i++) Write(histos, i * Vp8lEntropyGpu.HistoInts + Vp8lEntropyGpu.HPaletteCodeBits, i);
            var caches = Alloc(2 << bitsMax);
            var walk = Alloc(Vp8lCacheGpu.WalkInts * (bitsMax + 1));
            var est = _acc.Allocate1D<long>(bitsMax + 1);
            _arena.Add(est);
            var job = MakeJob(0, 0, bitsMax);
            for (int k = 0; k <= r.Cap / 50; k++) _cacheWalk(bitsMax + 1, argb.View, r.Buf.View, job.View, histos.View, caches.View, walk.View, 50);
            _estimate(bitsMax + 1, _tables.View, histos.View, est.View);
            _cachePick(1, est.View, job.View, bits.View);
            return bits;
        });
    }

    private void LocalCacheDev(Buf argb, Refs r, Buf bits)
    {
        Stage("local cache", () =>
        {
            var cache = Alloc(1 << MaxColorCacheBits);
            var st = Alloc(2);
            for (int k = 0; k <= r.Cap / 40; k++) _localCache(1, argb.View, r.Buf.View, bits.View, cache.View, st.View, 40);
        });
    }

    /// <summary>TraceBackwards with its job on the device (0 x 0: off).</summary>
    private void TraceBackwardsJob(Buf argb, Buf job, int pix, Buf ol, Refs src, Refs dst)
    {
        Stage("trace backwards", () =>
        {
            var histo = Alloc(Vp8lEntropyGpu.HistoInts);
            var ib = Alloc(Vp8lTraceGpu.IntInts(pix));
            var lb = _acc.Allocate1D<long>(Vp8lTraceGpu.LongInts(pix));
            _arena.Add(lb);
            _tracePlane(src.Cap, src.Buf.View, job.View, histo.View);
            _traceInit(pix, job.View, lb.View);
            _traceModel(1, _tables.View, histo.View, argb.View, job.View, ib.View, lb.View);
            for (int k = 0; k <= pix / 211; k++) _traceDp(1, argb.View, job.View, ol.View, ib.View, lb.View, 211);
            for (int k = 0; k <= pix / 300 + 1; k++) _traceBack(1, ib.View, 300);
            ib.View.SubView(Vp8lTraceGpu.Cc, 1024).MemSetToZero();
            for (int k = 0; k <= pix / 250 + 1; k++) _traceFollow(1, argb.View, job.View, ol.View, ib.View, dst.Buf.View, 250);
        });
    }

    /// <summary>VP8LGetBackwardReferences: refs[0] (with the cache), refs[1] (without, when doNoCache); the cache bits.</summary>
    private Buf GetBackwardReferences(Buf job, int pix, Buf argb, int quality, bool lowEffort, int lz77TypesToTry, int cacheBitsMax,
        bool doNoCache, Buf hashChain, Refs[] refs)
    {
        // libwebp's decisions on the device (Vp8lRefsPlanGpu): the host launches its whole sequence, nothing is read back;
        // the plan holds the chosen cache bits (0 at low effort)
        var plan = Alloc(Vp8lRefsPlanGpu.PlanInts);
        _planStart(1, plan.View);
        if (lowEffort)
        {
            // GetBackwardReferencesLowEffort
            Lz77(argb, job, pix, hashChain, refs[0]);
            Locality2D(refs[0], job);
            return plan;
        }
        Refs refsTmp = refs[doNoCache ? 2 : 1];
        var zeroBits = Alloc(1);
        Buf? hashChainBox = null;
        int refsInts = Vp8lBackwardRefsGpu.RefsInts(pix);
        for (int lz77Type = 1; lz77TypesToTry != 0; lz77TypesToTry &= ~lz77Type, lz77Type <<= 1)
        {
            if ((lz77TypesToTry & lz77Type) == 0) continue;
            switch (lz77Type)
            {
                case kLZ77RLE: Rle(argb, job, pix, refsTmp); break;
                case kLZ77Standard: Lz77(argb, job, pix, hashChain, refsTmp); break;
                case kLZ77Box: hashChainBox = Lz77Box(argb, job, pix, hashChain, refsTmp); break;
            }
            for (int i = 1; i >= 0; --i)
            {
                if (i == 1 && !doNoCache) continue;
                Buf bits = zeroBits;
                if (i == 0)
                {
                    bits = BestCacheSizeDev(argb, quality, refsTmp, cacheBitsMax);
                    LocalCacheDev(argb, refsTmp, bits);
                }
                // libwebp reuses the no-cache cost when the chosen bits are 0: the same histogram, the same estimate
                var est = EstimateBitsDev(refsTmp, bits.View);
                _planDecide(1, plan.View, est.View, i, lz77Type, bits.View);
                _planCopyIf(refsInts, plan.View, refsTmp.Buf.View, refs[i].Buf.View);   // clone (i = 1) / swap (i = 0) as a copy
            }
        }
        var traceJob = Alloc(Vp8lJob.Ints);
        var locJob = Alloc(Vp8lJob.Ints);
        var traceChain = hashChainBox != null ? Alloc(pix + 1) : hashChain;
        for (int i = 1; i >= 0; --i)
        {
            if (i == 1 && !doNoCache) continue;
            _planTrace(1, plan.View, i, quality, job.View, traceJob.View, locJob.View);
            if (hashChainBox != null) _planChain(pix + 1, plan.View, hashChain.View, hashChainBox.View, traceChain.View, pix + 1);
            TraceBackwardsJob(argb, traceJob, pix, traceChain, refs[i], refsTmp);
            var est = EstimateBitsDev(refsTmp, traceJob.View.SubView(Vp8lJob.CacheBits, 1));
            _planTraceDecide(1, plan.View, est.View, i);
            _planCopyIf(refsInts, plan.View, refsTmp.Buf.View, refs[i].Buf.View);
            Stage("2d locality", () => _loc2d(refs[i].Cap, refs[i].Buf.View, locJob.View));
            if (i == 1)
            {
                // libwebp's break: refs[0] = refs[1] and slot 0 skipped when both chose the same type without a cache
                _planBreak(1, plan.View);
                _planCopyIf(refsInts, plan.View, refs[1].Buf.View, refs[0].Buf.View);
            }
        }
        return plan;
    }

    // ------------------------------------------------------------------ histogram image, codes

    /// <summary>VP8LGetHistoImageSymbols: the clustering work buffer (histograms, symbols) and its layout.</summary>
    /// <summary>VP8LGetHistoImageSymbols for the job (size, cache bits, histogram bits on the device); rawMax: the most tiles.</summary>
    private (Buf W, Vp8lClusterGpu.Layout L) GetHistoImageSymbols(Buf job, int rawMax, Refs refs, int quality, bool lowEffort)
    {
        // timed by phase (VP8L_TIMING): build, combine bin, stochastic + greedy, remap
        {
            int raw = rawMax;   // the extent (the job's own raw size is on the device)
            var L = new Vp8lClusterGpu.Layout(raw, refs.Cap);
            var dW = Alloc(L.Ints);
            Stage("cluster build", () =>
            {
                for (int k = 0; k <= refs.Cap / 200; k++) _clWalk(1, refs.Buf.View, job.View, dW.View, 200);
                _clClear(raw, job.View, dW.View);
                _clAdd(refs.Cap, refs.Buf.View, job.View, dW.View);
                _clCost(raw, _tables.View, job.View, dW.View);
                _clCopy(1, job.View, dW.View, lowEffort ? 1 : 0);
                _clDecide(1, dW.View, quality, lowEffort ? 1 : 0);
            });
            // libwebp's entropy_combine branch on the device (the kernels read the decision)
            Stage("cluster combine bin", () =>
            {
                _clBin(1, job.View, dW.View, lowEffort ? 1 : 0);
                _clBinStart(64, job.View, dW.View);
                for (int k = 0; k <= raw / 50 + 1; k++)
                    _clCombine(1, _tables.View, job.View, dW.View, quality, lowEffort ? 1 : 0, 50);
                if (lowEffort) _clImageCost(raw, _tables.View, job.View, dW.View);
            });
            Stage("cluster stoch+greedy", () =>
            {
                int thresholdSize = (int)(1 + Vp8lEntropyGpu.DivRound((long)quality * quality * quality * (100 - 1), 100 * 100 * 100));
                _clStochStart(1, dW.View, thresholdSize, lowEffort ? 1 : 0);
                var cand = Alloc(Vp8lClusterGpu.CandBufferInts(raw));
                for (int k = 0; k <= raw / 7 + 1; k++) _clStoch(new KernelConfig(1, 64), _tables.View, job.View, dW.View, cand.View, 7);
                _clGreedy(new KernelConfig(1, 64), _tables.View, job.View, dW.View, cand.View);
            });
            Stage("cluster remap", () =>
            {
                _clRemapChoose(raw, _tables.View, job.View, dW.View);
                _clRemapFix(1, job.View, dW.View);
            });
            return (dW, L);
        }
    }

    /// <summary>GetHuffBitLengthsAndCodes for count histograms (at hist[ptrs[ptrAt + c]]): store descriptors, lengths, codes.</summary>
    /// <summary>GetHuffBitLengthsAndCodes for the histogram set info describes (device: its pointer list and count), launched
    /// over count (the most it can hold).</summary>
    private (Buf CDesc, Buf Lengths, Buf Codes) HuffCodes(Buf ptrs, Buf info, Buf hist, int count)
    {
        return Stage("huffman", () =>
        {
            const int slots = 64;
            var hdesc = Alloc(count * Vp8lGlueGpu.CodesPerHistogram * Vp8lHuffmanGpu.DescInts);
            var cdesc = Alloc(count * Vp8lGlueGpu.CodesPerHistogram * Vp8lStoreGpu.CodeDescInts);
            var lengths = Alloc(count * Vp8lGlueGpu.CodeInts);
            var codes = Alloc(count * Vp8lGlueGpu.CodeInts);
            var scratch = Alloc(Math.Min(count, slots) * Vp8lGlueGpu.ScratchPerHistogram);
            _codeDesc(count, ptrs.View, info.View, hist.View, hdesc.View, cdesc.View, slots);
            for (int first = 0; first < count; first += slots)
            {
                int n = Math.Min(slots, count - first);
                _huffman(n * Vp8lGlueGpu.CodesPerHistogram,
                    hdesc.View.SubView(first * Vp8lGlueGpu.CodesPerHistogram * Vp8lHuffmanGpu.DescInts, n * Vp8lGlueGpu.CodesPerHistogram * Vp8lHuffmanGpu.DescInts),
                    hist.View, lengths.View, codes.View, scratch.View, info.View.SubView(Vp8lGlueGpu.InfoTrees, 1),
                    first * Vp8lGlueGpu.CodesPerHistogram, Vp8lHuffmanGpu.MaxAllowedCodeLength);
            }
            return (cdesc, lengths, codes);
        });
    }

    private void StoreCodes(Bw bw, (Buf CDesc, Buf Lengths, Buf Codes) c, ArrayView<int> numHistograms)
    {
        Stage("store codes", () =>
        {
            var scratch = Alloc(Vp8lStoreGpu.StoreScratchInts(Vp8lEntropyGpu.MaxLiteral));
            _storeCodes(1, c.CDesc.View, numHistograms, c.Lengths.View, c.Codes.View, bw.Words.View, bw.State.View, scratch.View);
        });
    }

    /// <summary>StoreImageToBitMask (the job: width, histogram bits).</summary>
    private void StoreImage(Bw bw, Buf job, Refs refs, Buf symbols, (Buf CDesc, Buf Lengths, Buf Codes) c)
    {
        Stage("store image", () =>
        {
            _storeImageStart(1, bw.State.View);
            for (int k = 0; k <= refs.Cap / 97 + 1; k++)
                _storeImage(1, refs.Buf.View, job.View, symbols.View, c.CDesc.View, c.Lengths.View, c.Codes.View,
                    bw.Words.View, bw.State.View, 97);
        });
    }

    // ------------------------------------------------------------------ image encoders

    /// <summary>EncodeImageNoHuffman of a host-sized image.</summary>
    private void EncodeImageNoHuffman(Bw bw, Buf argb, int w, int h, int quality, bool lowEffort) =>
        EncodeImageNoHuffman(bw, argb, MakeJob(w, h), w * h, quality, lowEffort);

    /// <summary>
    /// EncodeImageNoHuffman of the job's image (its size on the device; 0 x 0 writes nothing: libwebp skipped the image);
    /// pix: the most pixels it can have.
    /// </summary>
    private void EncodeImageNoHuffman(Bw bw, Buf argb, Buf job, int pix, int quality, bool lowEffort)
    {
        var hashChain = HashChainFill(argb, job, pix, quality, lowEffort);
        var refs = new[] { NewRefs(pix), NewRefs(pix), NewRefs(pix) };
        var plan = GetBackwardReferences(job, pix, argb, quality, false, kLZ77Standard | kLZ77RLE, 0, false, hashChain, refs);
        var hist = Alloc(Vp8lEntropyGpu.HistoInts);
        var cacheBits = Alloc(1);
        _planCacheBits(1, plan.View, cacheBits.View);
        _setHistoBits(1, hist.View, cacheBits.View);
        _storeRefs(refs[0].Cap, refs[0].Buf.View, hist.View, 0);
        var ptrs = Alloc(1);   // the histogram at 0
        var info = Alloc(Vp8lGlueGpu.InfoInts);
        _noHuffInfo(1, job.View, info.View);
        var codes = HuffCodes(ptrs, info, hist, 1);
        _putBitsGated(1, bw.Words.View, bw.State.View, job.View, 0, 1);
        StoreCodes(bw, codes, info.View.SubView(Vp8lGlueGpu.InfoCount, 1));
        var symbols = Alloc(1);   // { 0 }
        StoreImage(bw, job, refs[0], symbols, codes);
    }

    /// <summary>
    /// EncodeImageInternal. Its decisions are the device's: the trial jobs from GetBackwardReferences' plan (the chosen
    /// cache bits), the cache and histogram-image headers, the histogram image's bits and whether it is written, the best
    /// trial. The host sizes buffers and launches from the worst case (w, h, histogramBitsIn).
    /// </summary>
    private void EncodeImageInternal(Bw bw, Buf argb, int w, int h, int quality, bool lowEffort, (int Lz77, bool DoNoCache)[] subConfigs,
        int cacheBits, int histogramBitsIn)
    {
        int pix = w * h;
        int rawMax = Sub(w, histogramBitsIn) * Sub(h, histogramBitsIn);
        var imgJob = MakeJob(w, h, histoBits: histogramBitsIn);
        // the best-of on the device: the prefix, the best trial and its size never come back to the host
        var best = NewBest();
        var bwInit = NewBw();
        BwCopyDev(bw, bwInit, best, Vp8lGlueGpu.BestOn);
        var bwBest = NewBw();
        var hashChain = HashChainFill(argb, imgJob, pix, quality, lowEffort);
        int cacheBitsInit = (cacheBits == 0) ? MaxColorCacheBits : cacheBits;
        var refsArray = new[] { NewRefs(pix), NewRefs(pix), NewRefs(pix) };
        foreach (var sub in subConfigs)
        {
            var plan = GetBackwardReferences(imgJob, pix, argb, quality, lowEffort, sub.Lz77, cacheBitsInit, sub.DoNoCache, hashChain, refsArray);
            for (int iCache = 0; iCache < (sub.DoNoCache ? 2 : 1); ++iCache)
            {
                // libwebp skips the no-cache trial when the chosen cache bits are 0; it would write the same bytes as the
                // first trial (same refs after libwebp's break, same cache bits), which never wins a strict <: run it anyway
                BwCopyDev(bwInit, bw, best, Vp8lGlueGpu.BestOn);
                var trialJob = Alloc(Vp8lJob.Ints);
                _trialJob(1, plan.View, imgJob.View, iCache, trialJob.View);
                var (dW, L) = GetHistoImageSymbols(trialJob, rawMax, refsArray[iCache], quality, lowEffort);
                var info = Alloc(Vp8lGlueGpu.InfoInts);
                _clusterInfo(1, trialJob.View, dW.View, info.View);
                var codes = HuffCodes(dW, info, dW, rawMax);
                _putCacheHeader(1, bw.Words.View, bw.State.View, trialJob.View);
                var histogramArgb = AllocImage(rawMax);
                var sizeOut = Alloc(1);
                _histoImage(1, trialJob.View, dW.View, histogramArgb.View, sizeOut.View);
                // VP8LOptimizeSampling runs whether or not libwebp writes the histogram image: with one histogram every
                // symbol is 0, so whatever it compacts, StoreImageToBitMask reads 0
                var bitsOut = Alloc(1);
                _optimizeSampling(1, histogramArgb.View, trialJob.View, MaxHuffmanBits, bitsOut.View);
                _putHistoHeader(1, bw.Words.View, bw.State.View, sizeOut.View, bitsOut.View);
                var subJob = Alloc(Vp8lJob.Ints);
                var storeJob = Alloc(Vp8lJob.Ints);
                _histoSubJob(1, sizeOut.View, bitsOut.View, trialJob.View, subJob.View, storeJob.View);
                EncodeImageNoHuffman(bw, histogramArgb, subJob, rawMax, quality, lowEffort);
                StoreCodes(bw, codes, sizeOut.View);
                StoreImage(bw, storeJob, refsArray[iCache], histogramArgb, codes);
                KeepIfSmaller(bw, bwBest, best);
            }
        }
        BwCopyDev(bwBest, bw, best, Vp8lGlueGpu.BestOn);
    }

    // ------------------------------------------------------------------ VP8LEncodeStream

    /// <summary>
    /// VP8LEncodeStream (thread_level 0) of the picture argb (stride = width; libwebp's non-exact transparent-pixel
    /// replacement already applied, as the reference's EncodeStream expects): the stream bytes, after prefixBits bits of
    /// prefix (the VP8L header the caller writes: (value, bits) pairs).
    /// </summary>
    public byte[] EncodeStream(uint[] picture, int width, int height, float qualityF, int method, int nearLossless, bool exact,
        (int Value, int Bits)[] prefix)
    {
        try
        {
            int pix = width * height;
            _bwWords = 8 * pix + (1 << 16);
            var bw = NewBw();
            foreach (var (v, b) in prefix) PutBits(bw, v, b);
            var picArgb = AllocImage(pix);
            picArgb.View.SubView(0, pix).CopyFromCPU(picture.Select(v => (int)v).ToArray());
            EncodeStreamCore(bw, picArgb, width, height, qualityF, method, nearLossless, exact);
            return BwBytes(bw);
        }
        finally
        {
            FreeArena();
        }
    }

    /// <summary>
    /// libwebp's ALPH payload (EncodeAlpha / ApplyFiltersAndEncode / EncodeAlphaInternal / EncodeLossless): alpha_quality
    /// (below 100: QuantizeLevels), alpha_filtering (0 none, 1 fast, 2 best), alpha_compression (0 raw, 1 lossless), effort
    /// level = config->method. Header byte + data.
    /// </summary>
    public byte[] EncodeAlph(byte[] plane, int width, int height, int effort, int alphaQuality, int alphaFiltering, int alphaCompression)
    {
        try
        {
            int n = width * height;
            _bwWords = 8 * n + (1 << 16);
            const int FilterNone = 0, FilterFast = 1, FilterBest = 2;
            int filter = alphaFiltering == 0 ? FilterNone : alphaFiltering == 1 ? FilterFast : FilterBest;
            if (alphaCompression == 0) filter = FilterNone;   // filtering makes no impact on the raw size
            var bytes = _acc.Allocate1D(plane);
            _arena.Add(bytes);
            var p = Alloc(n);
            _widen(n, bytes.View, p.View);
            bool reduceLevels = alphaQuality < 100;
            if (reduceLevels) Stage("quantize levels", () =>
            {
                int levels = (alphaQuality <= 70) ? (2 + alphaQuality / 5) : (16 + (alphaQuality - 70) * 8);
                var q = Alloc(Vp8lAlphaGpu.QuantInts);
                var d = _acc.Allocate1D<double>(Vp8lAlphaGpu.QuantDoubles);
                _arena.Add(d);
                _quantCount(n, p.View, q.View);
                _quantize(1, q.View, d.View, n, levels);
                _quantRemap(n, p.View, q.View);
            });
            // GetFilterMap
            int tryMap;
            if (filter == FilterFast)
            {
                var bins = Alloc(Vp8lAlphaGpu.FilterBinsInts);
                var mapOut = Alloc(1);
                _filterBins(Vp8lAlphaGpu.FilterSampleRows(height) + height, p.View, bins.View, width, height);
                _filterPick(1, bins.View, effort, mapOut.View);
                tryMap = Read(mapOut, 0);
            }
            else tryMap = filter == FilterNone ? 1 : 15;
            byte[]? best = null;
            for (int f = 0; tryMap != 0; ++f, tryMap >>= 1)
            {
                if ((tryMap & 1) == 0) continue;
                // EncodeAlphaInternal
                var argb = AllocImage(n);
                var filtered = Alloc(n);
                Stage("alpha filter", () => _filterToGreen(n, p.View, argb.View, filtered.View, width, f));
                int method = alphaCompression;
                byte[]? output = null;
                if (method != 0)
                {
                    float quality = (!reduceLevels && effort == 6) ? 100f : 8f * effort;
                    var bw = NewBw();
                    EncodeStreamCore(bw, argb, width, height, quality, effort, 100, true);
                    output = BwBytes(bw);
                    if (output.Length > n) method = 0;
                }
                if (method == 0)
                {
                    _acc.Synchronize();
                    output = filtered.View.SubView(0, n).GetAsArray1D().Select(v => (byte)v).ToArray();
                }
                var trial = new byte[1 + output!.Length];
                trial[0] = (byte)(method | (f << 2) | (reduceLevels ? 1 << 4 : 0));
                output.CopyTo(trial, 1);
                if (best == null || trial.Length < best.Length) best = trial;
            }
            return best!;
        }
        finally
        {
            FreeArena();
        }
    }

    private void EncodeStreamCore(Bw bw, Buf picArgb, int width, int height, float qualityF, int method, int nearLossless, bool exact)
    {
        int pix = width * height;
        bool lowEffort = method == 0;
        // ---- EncoderAnalyze
        var pal = Alloc(Vp8lPaletteGpu.PalInts);
        var palScratch = Alloc(2048);
        int paletteSize = Stage("color palette", () =>
        {
            _colorPalette(1, picArgb.View, width, height, width, palScratch.View, pal.View);
            return Read(pal, Vp8lPaletteGpu.PCount);
        });
        bool usePaletteAvail = paletteSize <= MaxPaletteSize;
        if (!usePaletteAvail) paletteSize = 0;
        int histoBits = Vp8lAnalyzeGpu.HistoBits(method, usePaletteAvail, width, height);
        int transformBits = Vp8lAnalyzeGpu.TransformBits(method, histoBits);
        int predictorTransformBits = transformBits, crossColorTransformBits = transformBits;
        var configs = new List<(int EntropyIdx, int Sorting)>();
        int nLz77s;
        bool doNoCache = false;
        bool redAndBlueAlwaysZero = false;
        if (lowEffort)
        {
            configs.Add((usePaletteAvail ? kPalette : kSpatialSubGreen, usePaletteAvail ? kSortedDefault : kUnusedPalette));
            nLz77s = 1;
        }
        else
        {
            nLz77s = (paletteSize > 0 && paletteSize <= 16) ? 2 : 1;
            var histo = Alloc(Vp8lAnalyzeGpu.HistoInts);
            var res = Alloc(Vp8lAnalyzeGpu.ResultInts);
            int minEntropyIx = Stage("analyze entropy", () =>
            {
                _anHisto(pix, picArgb.View, width, height, width, histo.View);
                _anChoose(1, _tables.View, histo.View, pal.View, MakeJob(width, height, bits: transformBits).View, res.View);
                return Read(res, 0);
            });
            redAndBlueAlwaysZero = Read(res, 1) != 0;
            if (method == 6 && qualityF == 100)
            {
                doNoCache = true;
                for (int i = 0; i < kNumEntropyIx; ++i)
                {
                    if ((i != kPalette && i != kPaletteAndSpatial) || usePaletteAvail)
                    {
                        if (usePaletteAvail && (i == kPalette || i == kPaletteAndSpatial))
                        {
                            for (int sorting = 0; sorting < kPaletteSortingNum; ++sorting)
                            {
                                if (sorting == kUnusedPalette || sorting == kSortedDefault) continue;
                                configs.Add((i, sorting));
                            }
                        }
                        else configs.Add((i, kUnusedPalette));
                    }
                }
            }
            else
            {
                configs.Add((minEntropyIx, usePaletteAvail ? kMinimizeDelta : kUnusedPalette));
                if (qualityF >= 75 && method == 5)
                {
                    doNoCache = true;
                    if (minEntropyIx == kPalette) configs.Add((kPaletteAndSpatial, kMinimizeDelta));
                }
            }
        }
        var subConfigs = new (int Lz77, bool DoNoCache)[nLz77s];
        for (int j = 0; j < nLz77s; ++j) subConfigs[j] = (j == 0 ? kLZ77Standard | kLZ77RLE : kLZ77Box, doNoCache);

        // ---- EncodeStreamHook
        int quality = (int)qualityF;
        var best = NewBest();
        var bwInit = NewBw();
        BwCopyDev(bw, bwInit, best, Vp8lGlueGpu.BestOn);
        var bwBest = NewBw();
        // the transform buffer's bookkeeping (AllocateTransformBuffer: argb_content resets when it grows)
        long transformMemSize = 0;
        int argbContent = kEncoderNone;
        int currentWidth = width;
        var argb = AllocImage(pix);
        var cooc = Alloc(256 * 256);
        var sortScratch = Alloc(768);
        foreach (var (entropyIdx, sorting) in configs)
        {
            bool usePalette = entropyIdx == kPalette || entropyIdx == kPaletteAndSpatial;
            bool useSubtractGreen = entropyIdx == kSubGreen || entropyIdx == kSpatialSubGreen;
            bool usePredict = entropyIdx == kSpatial || entropyIdx == kSpatialSubGreen || entropyIdx == kPaletteAndSpatial;
            bool useCrossColor = !(lowEffort || usePalette) && !redAndBlueAlwaysZero && usePredict;
            int cacheBits = 0;

            void AllocateTransformBuffer(int w, int h)
            {
                long imageSize = (long)w * h;
                long argbScratchSize = usePredict ? (w + 1) * 2 + (w * 2 + 3) / 4 : 0;
                long transformDataSize = (usePredict || useCrossColor) ? (long)Sub(w, 2) * Sub(h, 2) : 0;
                const long maxAlignmentInWords = (31 + 3) / 4;
                long memSize = imageSize + maxAlignmentInWords + argbScratchSize + maxAlignmentInWords + transformDataSize;
                if (transformMemSize == 0 || memSize > transformMemSize)
                {
                    transformMemSize = memSize;
                    argbContent = kEncoderNone;
                }
                currentWidth = w;
            }

            bool useNearLossless = nearLossless < 100 && !usePalette && !usePredict;
            if (useNearLossless)
            {
                AllocateTransformBuffer(width, height);
                if (argbContent != kEncoderNearLossless)
                {
                    // VP8ApplyNearLossless: limit bits down to 1, ping-ponging; the result into argb
                    int limitBits = NearLosslessBits(nearLossless);
                    var tmp = AllocImage(pix);
                    Buf src = picArgb, dst = (limitBits % 2 == 1) ? argb : tmp;
                    Stage("near-lossless", () =>
                    {
                        for (int bits = limitBits; bits >= 1; bits--)
                        {
                            _nearLossless(pix, src.View, dst.View, width, height, bits);
                            src = dst;
                            dst = (dst == argb) ? tmp : argb;
                        }
                    });
                }
                argbContent = kEncoderNearLossless;
            }
            else argbContent = kEncoderNone;

            if (usePalette)
            {
                // PaletteSort (enc->palette persists across the configs)
                Stage("palette sort", () =>
                {
                    if (sorting == kModifiedZeng)
                    {
                        cooc.MemSetToZero();
                        _idxMapSorted(256, pal.View);
                        _cooc(pix, picArgb.View, width, height, pal.View, cooc.View);
                    }
                    _paletteSort(1, sorting, pal.View, cooc.View, sortScratch.View);
                    _idxMap(256, pal.View);
                });
                // EncodePalette
                var tmpPalette = AllocImage(MaxPaletteSize);
                var encLen = Alloc(1);
                _paletteDeltas(1, pal.View, tmpPalette.View, encLen.View);
                PutBits(bw, 1, 1);
                PutBits(bw, 3, 2);
                _putBitsFrom(1, bw.Words.View, bw.State.View, encLen.View, 0, -1, 8);   // encoded_palette_size - 1
                var palJob = Alloc(Vp8lJob.Ints);
                _lengthJob(1, encLen.View, palJob.View);
                EncodeImageNoHuffman(bw, tmpPalette, palJob, MaxPaletteSize, 20, lowEffort);
                // MapImageFromPalette
                int xbits = Vp8lPaletteGpu.XBits(paletteSize);
                AllocateTransformBuffer(Sub(width, xbits), height);
                argb.MemSetToZero();
                Stage("apply palette", () => _applyPalette(width * height, picArgb.View, width, height, pal.View, argb.View));
                argbContent = kEncoderPalette;
                if (paletteSize < (1 << MaxColorCacheBits)) cacheBits = Vp8lStoreGpu.BitsLog2Floor((uint)paletteSize) + 1;
            }
            if (argbContent != kEncoderNearLossless && argbContent != kEncoderPalette)
            {
                // MakeInputImageCopy
                AllocateTransformBuffer(width, height);
                if (argbContent != kEncoderARGB)
                {
                    Copy(picArgb, argb, pix);
                    argbContent = kEncoderARGB;
                }
            }
            int cw = currentWidth;
            if (useSubtractGreen)
            {
                PutBits(bw, 1, 1);
                PutBits(bw, 2, 2);
                Stage("subtract green", () => _subtractGreen(cw * height, argb.View));
            }
            if (usePredict)
            {
                // ApplyPredictFilter
                int nearLosslessStrength = usePalette ? 100 : nearLossless;
                int maxBits = Vp8lAnalyzeGpu.ClampBits(cw, height, predictorTransformBits, 2, MaxTransformBits, MaxPredictorImageSize);
                int minBits = Vp8lAnalyzeGpu.ClampBits(cw, height, maxBits - 2 * (method > 4 ? method - 4 : 0), 2, MaxTransformBits, MaxPredictorImageSize);
                int maxQ = 1 << NearLosslessBits(nearLosslessStrength);
                var image = AllocImage(Sub(cw, minBits) * Sub(height, minBits));
                var pjob = MakeJob(cw, height, bits: maxBits, minBits: minBits, maxQuant: maxQ, flags: useSubtractGreen ? Vp8lJob.FlagSubGreen : 0);
                var bestBits = Stage("predictor", () =>
                {
                    var l = new Vp8lPredictorGpu.Layout(cw, height, minBits, maxBits);
                    var pw = Alloc(l.Ints);
                    var costs = _acc.Allocate1D<long>(64);
                    _arena.Add(costs);
                    if (lowEffort) _prLow(Sub(cw, maxBits) * Sub(height, maxBits), image.View, pw.View, pjob.View);
                    else
                    {
                        _prSearchStart(1, pw.View, pjob.View);
                        int tiles = Sub(cw, minBits) * Sub(height, minBits);
                        for (int k = 0; k <= tiles / 13 + 1; k++)
                            _prSearch(new KernelConfig(1, 64), _tables.View, argb.View, pw.View, costs.View, pjob.View, exact ? 1 : 0, 13);
                        _prChoose(1, _tables.View, pw.View, pjob.View, image.View);
                    }
                    if (lowEffort || (exact && maxQ == 1))
                    {
                        // no source rewrites: one thread a pixel
                        var res = Alloc(cw * height);
                        _prResiduals(cw * height, argb.View, res.View, image.View, pw.View, pjob.View, lowEffort ? 1 : 0);
                        Copy(res, argb, cw * height);
                    }
                    else
                    {
                        _prCopyStart(1, pw.View, pjob.View);
                        for (int k = 0; k <= height / 5 + 1; k++)
                            _prCopy(1, argb.View, pw.View, image.View, pjob.View, lowEffort ? 1 : 0, exact ? 1 : 0, 5);
                    }
                    var bitsOut = Alloc(1);
                    _prBits(1, pw.View, bitsOut.View);
                    return bitsOut;
                });
                PutBits(bw, 1, 1);
                PutBits(bw, 0, 2);
                _putBitsFrom(1, bw.Words.View, bw.State.View, bestBits.View, 0, -2, 3);
                var subJob = Alloc(Vp8lJob.Ints);
                _subsampleJob(1, pjob.View, bestBits.View, subJob.View);
                EncodeImageNoHuffman(bw, image, subJob, Sub(cw, minBits) * Sub(height, minBits), quality, lowEffort);
            }
            if (useCrossColor)
            {
                // ApplyCrossColorFilter
                int bits = crossColorTransformBits;
                var image = AllocImage(Sub(cw, bits) * Sub(height, bits));
                var xjob = MakeJob(cw, height, bits: bits);
                var bestBits = Stage("cross color", () =>
                {
                    var st = Alloc(Vp8lCrossColorGpu.StateInts);
                    int tiles = Sub(cw, bits) * Sub(height, bits);
                    for (int k = 0; k <= tiles / 7 + 1; k++)
                        _crossColor(new KernelConfig(1, 64), _tables.View, argb.View, image.View, st.View, xjob.View, quality, 7);
                    var bitsOut = Alloc(1);
                    _optimizeSampling(1, image.View, xjob.View, MaxTransformBits, bitsOut.View);
                    return bitsOut;
                });
                PutBits(bw, 1, 1);
                PutBits(bw, 1, 2);
                _putBitsFrom(1, bw.Words.View, bw.State.View, bestBits.View, 0, -2, 3);
                var subJob = Alloc(Vp8lJob.Ints);
                _subsampleJob(1, xjob.View, bestBits.View, subJob.View);
                EncodeImageNoHuffman(bw, image, subJob, Sub(cw, bits) * Sub(height, bits), quality, lowEffort);
            }
            PutBits(bw, 0, 1);   // no more transforms
            EncodeImageInternal(bw, argb, cw, height, quality, lowEffort, subConfigs, cacheBits, histoBits);
            KeepIfSmaller(bw, bwBest, best);
            BwCopyDev(bwInit, bw, best, Vp8lGlueGpu.BestOn);   // VP8LBitWriterReset
        }
        BwCopyDev(bwBest, bw, best, Vp8lGlueGpu.BestOn);
    }
}

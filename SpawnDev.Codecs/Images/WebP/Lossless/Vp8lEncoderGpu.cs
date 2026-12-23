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
using SpawnDev.ILGPU;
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

    /// <summary>CalculateBestCacheSize's starting histograms, one per cache size: zero but HPaletteCodeBits = the size (one copy
    /// a call instead of a memset and MaxColorCacheBits + 1 uploads).</summary>
    private readonly Buf _cacheHistoTemplate;
    private readonly MemoryBuffer1D<long, Stride1D.Dense> _tables;
    private readonly List<IDisposable> _arena = new();

    // ------------------------------------------------------------------ stage timing (VP8L_TIMING=1: synchronize around each stage)
    /// <summary>Times every stage (synchronizing around each): for profiling, off by default.</summary>
    public static bool Timing { get; set; }

    /// <summary>
    /// Threads of the cross color and clustering group kernels' one workgroup (0 = auto: 256, or the accelerator's limit
    /// if lower); the per-tile / per-candidate work is split over them. A bench setting (VP8L_GROUP).
    /// </summary>
    public static int GroupThreadsOverride { get; set; }

    internal static int WideGroupSize(Accelerator acc) => Math.Min(GroupThreadsOverride > 0 ? GroupThreadsOverride : DefaultWideGroup(acc),
        Math.Min(Vp8lCrossColorGpu.MaxGroup, acc.MaxNumThreadsPerGroup));

    /// <summary>
    /// 256 threads on a GPU; 64 where a group's threads and barriers are emulated (the CPU accelerators: a 256-thread
    /// search took the first CPU encode from seconds to 309 s). The results do not depend on the width.
    /// </summary>
    private static int DefaultWideGroup(Accelerator acc) =>
        acc.AcceleratorType is AcceleratorType.CPU or AcceleratorType.Velocity ? 64 : Vp8lCrossColorGpu.MaxGroup;

    private int WideGroup => WideGroupSize(_acc);
    public static readonly Dictionary<string, (double Ms, int Calls, int Ops)> Profile = new();
    private readonly System.Diagnostics.Stopwatch _sw = System.Diagnostics.Stopwatch.StartNew();
    private string? _stage;
    private double _stageStart;

    /// <summary>Times a stage (nested stages count only in the outermost).</summary>
    // ------------------------------------------------------------------ launch recording (the browser's pacing)
    //
    // The async entry points RECORD the encode's launches and host stream operations (no value is read back before the
    // end: every decision is on the device), then replay them through a LaunchPacer: a browser's WebGPU records every
    // dispatch into one command encoder until a flush, and an encode is thousands of short launches (one command buffer
    // with thousands of live bind groups ran Dawn's D3D12 descriptor heaps out: device lost). The sync entry points launch
    // directly (desktop).

    private List<Action>? _recording;
    /// <summary>Which method recorded each operation, while a test measures launches (<see cref="LaunchPacer.LaunchTimes"/>); else null.</summary>
    private List<string>? _recordedBy;

    /// <summary>What each recorded operation counts for in the replay's pacing: 1, or <see cref="HeavyWeight"/> within <see cref="Heavy"/>.</summary>
    private readonly List<int> _weights = new();
    private int _weight = 1;

    /// <summary>
    /// A long launch (up to ~0.1 s on a slow GPU) among the recorded ones counts for 32, so a submission has 8 of them at most: 256 in one command buffer would
    /// take longer than the OS lets a GPU work (~2 s).
    /// </summary>
    private const int HeavyWeight = 32;

    /// <summary>Records what <paramref name="launches"/> launches as long launches.</summary>
    private void Heavy(Action launches)
    {
        _weight = HeavyWeight;
        try { launches(); }
        finally { _weight = 1; }
    }

    private void Record(Action op)
    {
        _recording!.Add(op);
        _weights.Add(_weight);
        _recordedBy?.Add(LaunchPacer.Caller(nameof(Record), nameof(Op), nameof(D), nameof(Stage), nameof(Heavy)));
    }

    /// <summary>A loaded kernel that is recorded while an async entry point records, launched directly otherwise.</summary>
    private Action<T1, T2> D<T1, T2>(Action<T1, T2> k) => (a1, a2) =>
    {
        if (_recording != null) Record(() => k(a1, a2));
        else k(a1, a2);
    };

    private Action<T1, T2, T3> D<T1, T2, T3>(Action<T1, T2, T3> k) => (a1, a2, a3) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3));
        else k(a1, a2, a3);
    };

    private Action<T1, T2, T3, T4> D<T1, T2, T3, T4>(Action<T1, T2, T3, T4> k) => (a1, a2, a3, a4) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4));
        else k(a1, a2, a3, a4);
    };

    private Action<T1, T2, T3, T4, T5> D<T1, T2, T3, T4, T5>(Action<T1, T2, T3, T4, T5> k) => (a1, a2, a3, a4, a5) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5));
        else k(a1, a2, a3, a4, a5);
    };

    private Action<T1, T2, T3, T4, T5, T6> D<T1, T2, T3, T4, T5, T6>(Action<T1, T2, T3, T4, T5, T6> k) => (a1, a2, a3, a4, a5, a6) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6));
        else k(a1, a2, a3, a4, a5, a6);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7> D<T1, T2, T3, T4, T5, T6, T7>(Action<T1, T2, T3, T4, T5, T6, T7> k) => (a1, a2, a3, a4, a5, a6, a7) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7));
        else k(a1, a2, a3, a4, a5, a6, a7);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8> D<T1, T2, T3, T4, T5, T6, T7, T8>(Action<T1, T2, T3, T4, T5, T6, T7, T8> k) => (a1, a2, a3, a4, a5, a6, a7, a8) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8));
        else k(a1, a2, a3, a4, a5, a6, a7, a8);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9> D<T1, T2, T3, T4, T5, T6, T7, T8, T9>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15);
    };

    private Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15, T16> D<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15, T16>(Action<T1, T2, T3, T4, T5, T6, T7, T8, T9, T10, T11, T12, T13, T14, T15, T16> k) => (a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16) =>
    {
        if (_recording != null) Record(() => k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16));
        else k(a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15, a16);
    };

    /// <summary>A host stream operation (upload, memset, device copy) in launch order: recorded or run.</summary>
    private void Op(Action a)
    {
        if (_recording != null) Record(a);
        else a();
    }

    /// <summary>
    /// The replay's pacing: a submit every ReplayFlushEvery operations, a wait for the GPU every ReplayWaitEvery. The
    /// launches are short and bounded (LaunchScale keeps each to a few ms). Measured by SpawnGen (Chrome on an RTX 2060, a
    /// 25-frame 512x352 m4 save with libwebp's alpha, warm): 8 / 32 43.7 s, 64 / 256 23.6, 256 / 1024 20.4, 1024 / 4096
    /// 19.7, no pacing 22.8; 256 / 1024 keeps most of it with less work in flight. Settable (WebPLosslessEncoderGpu.LibwebpReplayPacing).
    /// </summary>
    internal static int ReplayFlushEvery = 256, ReplayWaitEvery = 1024;

    /// <summary>Operations of the last replay (measurements).</summary>
    internal static int LastReplayOps;

    /// <summary>
    /// Diagnostics (WebPLosslessEncoderGpu.LibwebpProfiling): the replay of a recorded encode synchronizes with the GPU at
    /// every top-level stage boundary and adds the stage's time to Profile (GPU-honest per stage, the encode slower).
    /// </summary>
    internal static bool ReplayProfiling;

    // the recorded encode's stage boundaries (operation index, stage, begin), when ReplayProfiling
    private List<(int At, string Name, bool Begin)>? _markers;

    private void BeginRecording()
    {
        _recording = new List<Action>();
        _weights.Clear();
        _recordedBy = LaunchPacer.LaunchTimes != null ? new List<string>() : null;
        _markers = ReplayProfiling ? new List<(int, string, bool)>() : null;
    }

    /// <summary>Replays what BeginRecording started recording, paced; profiled per stage when ReplayProfiling.</summary>
    private async Task ReplayRecordedAsync()
    {
        var ops = _recording!;
        var markers = _markers;
        _recording = null;
        _markers = null;
        if (markers == null)
        {
            await ReplayAsync(ops);
            return;
        }
        LastReplayOps = ops.Count;
        var pacer = new LaunchPacer(_acc, ReplayFlushEvery, ReplayWaitEvery);
        int m = 0, startOp = 0;
        double start = 0;
        for (int i = 0; i <= ops.Count; i++)
        {
            for (; m < markers.Count && markers[m].At == i; m++)
            {
                await _acc.SynchronizeAsync();
                double now = _sw.Elapsed.TotalMilliseconds;
                if (markers[m].Begin) { start = now; startOp = i; }
                else
                {
                    var e = Profile.GetValueOrDefault(markers[m].Name);
                    Profile[markers[m].Name] = (e.Ms + now - start, e.Calls + 1, e.Ops + i - startOp);
                }
            }
            if (i == ops.Count) break;
            ops[i]();
            await pacer.LaunchedAsync(null, _weights[i]);
        }
    }

    /// <summary>Replays the recorded operations, paced (see ReplayFlushEvery / ReplayWaitEvery).</summary>
    private async Task ReplayAsync(List<Action> ops)
    {
        LastReplayOps = ops.Count;
        var pacer = new LaunchPacer(_acc, ReplayFlushEvery, ReplayWaitEvery);
        var owners = _recordedBy;
        _recordedBy = null;
        for (int i = 0; i < ops.Count; i++)
        {
            ops[i]();
            await pacer.LaunchedAsync(owners?[i], _weights[i]);
        }
    }

    private T Stage<T>(string name, Func<T> f)
    {
        if (_recording != null && ReplayProfiling && _stage == null)
        {
            // a recorded encode being profiled: the replay synchronizes at these boundaries (ReplayRecordedAsync)
            _stage = name;
            _markers!.Add((_recording.Count, name, true));
            try { return f(); }
            finally
            {
                _markers.Add((_recording.Count, name, false));
                _stage = null;
            }
        }
        if (!Timing || _stage != null || _recording != null) return f();
        _acc.Synchronize();
        _stage = name;
        _stageStart = _sw.Elapsed.TotalMilliseconds;
        try { var r = f(); _acc.Synchronize(); return r; }
        finally
        {
            double ms = _sw.Elapsed.TotalMilliseconds - _stageStart;
            var e = Profile.GetValueOrDefault(name);
            Profile[name] = (e.Ms + ms, e.Calls + 1, e.Ops);
            _stage = null;
        }
    }

    private void Stage(string name, Action a) => Stage(name, () => { a(); return 0; });

    /// <summary>The profile as lines (the slowest stage first), empty when Timing was off.</summary>
    /// <summary>Timing only: per clustering call, the histograms before / after the stochastic + greedy phase, its iterations and outer limit.</summary>
    private static readonly List<(int Before, int After, int Iters, int Outer)> ClusterStats = new();

    public static IEnumerable<string> ProfileLines()
    {
        if (Profile.Count == 0) yield break;
        double total = Profile.Values.Sum(v => v.Ms);
        foreach (var kv in Profile.OrderByDescending(k => k.Value.Ms))
            yield return $"  {kv.Key,-22} {kv.Value.Ms,10:F1} ms {100 * kv.Value.Ms / total,5:F1}%  {kv.Value.Calls,7} calls{(kv.Value.Ops > 0 ? $" {kv.Value.Ops,7} ops" : "")}";
        if (ClusterStats.Count > 0)
        {
            yield return $"  clustering calls {ClusterStats.Count}: histograms before stochastic avg {ClusterStats.Average(c => c.Before):F0} max {ClusterStats.Max(c => c.Before)}, after avg {ClusterStats.Average(c => c.After):F0}; iterations avg {ClusterStats.Average(c => c.Iters):F0} max {ClusterStats.Max(c => c.Iters)} (outer limit avg {ClusterStats.Average(c => c.Outer):F0})";
            foreach (var g in ClusterStats.GroupBy(c => c.Before < 32 ? "<32" : c.Before < 64 ? "32-63" : c.Before < 128 ? "64-127" : c.Before < 256 ? "128-255" : ">=256"))
                yield return $"    before {g.Key,-8} {g.Count(),5} calls, iterations sum {g.Sum(c => c.Iters)}";
        }
    }

    // ------------------------------------------------------------------ kernels
    private Action<Index1D, ArrayView<int>> _hashInit;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _chainStart;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _chain;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _search;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _extend;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _lz77;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _rle;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _loc2d;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _boxCounts;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _boxWindow;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _boxSearch;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _boxPick;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _storeRefs;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>> _estimate;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _cacheWalk;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _cachePick;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _localCache;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _tracePlane;
    private Action<Index1D, ArrayView<int>, ArrayView<long>> _traceInit;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>> _traceModel;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int> _traceDp;
    private Action<Index1D, ArrayView<int>, int> _traceBack;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _traceFollow;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clWalk;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clClear;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _clAdd;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _clCost;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _clCopy;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clCopyUsed;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _clBin;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clBinStart;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int, int> _clCombine;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>> _clImageCost;
    private Action<Index1D, ArrayView<int>, int, int> _clStochStart;
    private Action<Index1D, ArrayView<int>, int, int> _clDecide;
    private Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clStoch;
    private Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _clGreedy;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int> _clRemapChoose;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _clRemapFix, _clRemapClear, _clRemapAdd;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _huffman;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _codeDesc;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _codeDescShared;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _clusterInfo;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _storeCodes;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _storeImage;
    private Action<Index1D, ArrayView<int>> _storeImageStart;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _putBits;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _histoImage;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>> _optimizeSampling;
    private Action<Index1D, ArrayView<int>, int, int, int, ArrayView<int>> _colorPalette;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _colorPaletteFinish;
    private Action<Index1D, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _paletteSort;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _idxMap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _idxMapSorted;
    private Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _cooc;
    private Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _applyPalette;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _paletteDeltas;
    private Action<Index1D, ArrayView<int>, int, int, int, ArrayView<int>> _anHisto;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _anChoose;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int> _subtractGreen;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _prSearchStart;
    private Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int> _prSearch;
    private Action<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prChoose;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _prLow;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _prBits;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _prCopyStart;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _prCopy;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _prResiduals;
    private Action<KernelConfig, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _crossColor;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, ArrayView<int>, int> _nearLossless;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>> _widen;
    private Action<Index1D, ArrayView<int>> _planStart;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _bwCopyWords;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _bwCopyState;
    private Action<Index1D, ArrayView<int>> _bestStart;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _bestDecide;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _setHistoBits;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int, int, ArrayView<int>> _planDecide;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _planCopyIf;
    private Action<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>> _planTrace;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>> _trialJob;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _putCacheHeader;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _putHistoHeader;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> _histoSubJob;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _putBitsGated;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _noHuffInfo;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> _subsampleJob;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _lengthJob;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, ArrayView<int>> _importRgba;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>> _riff;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>> _payload;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>> _writerBytes;
    private Action<Index1D, ArrayView<int>, int, int, int, ArrayView<int>, ArrayView<int>> _analysisPlan;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int, int, ArrayView<int>, ArrayView<int>,
        ArrayView<int>> _slotPlan;
    private Action<Index1D, ArrayView<int>, int, ArrayView<int>, ArrayView<int>> _gateSlot;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _gatedCopy;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _putBitsFromGated;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, ArrayView<int>, int> _filterToGreenFrom;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>, int, int> _alphHeader;
    private Action<Index1D, ArrayView<int>, int, int, ArrayView<int>> _alphRawDecide;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, ArrayView<int>> _alphRawWords;
    private Action<Index1D, ArrayView<int>, int, ArrayView<int>> _alphRawState;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _bestDecideGated;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> _putBitsFrom;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> _planChain;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int> _planTraceDecide;
    private Action<Index1D, ArrayView<int>> _planBreak;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _planCacheBits;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _quantCount;
    private Action<Index1D, ArrayView<int>, ArrayView<double>, int, int> _quantize;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _quantRemap;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> _filterToGreen;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _filterBins;
    private Action<Index1D, ArrayView<int>, int, ArrayView<int>> _filterPick;

    /// <summary>
    /// Loads the encoder's kernels (asynchronously: the browser backends compile after returning to the event loop) under
    /// F64EmulationMode.Ieee: the entropy's correctly rounded log and QuantizeLevels' k-means must round as IEEE doubles do
    /// (backends with native doubles ignore the mode).
    /// </summary>
    public static async Task<Vp8lEncoderGpu> CreateAsync(Accelerator acc, long[]? tables = null)
    {
        var enc = new Vp8lEncoderGpu(acc, tables ?? Vp8lTables.EntropyTables);
        // one batch: the ILGPU compiler cache is released after it (KernelLoadBatch: the browser's .NET heap)
        using (SpawnDev.ILGPU.F64EmulationScope.Use(SpawnDev.ILGPU.F64EmulationMode.Ieee))
        {
            await KernelLoadBatch.RunAsync(acc, enc.LoadKernelsAsync);
            await enc.PrecompileGroupKernelsAsync();
        }
        return enc;
    }

    /// <summary>A synchronous load (the loaders have no async overload with a specialization) after a yield to the event loop.</summary>
    private static async Task<T> LoadSpecializedAsync<T>(Func<T> load)
    {
        await Task.Yield();
        return load();
    }

    /// <summary>
    /// WebGPU: build the explicitly grouped kernels' pipelines (stochastic and greedy clustering, predictor search, cross
    /// color) for <see cref="WideGroup"/> now, all at once on the browser's compile threads. Otherwise each compiles at its
    /// first launch, one at a time with the queue waiting (SpawnGen, Chrome on an RTX 2060: ~12 s of a first save). The
    /// caller's F64 scope must be the loads' (the same compiled kernels). Other backends: nothing to do.
    /// </summary>
    private Task PrecompileGroupKernelsAsync()
    {
        if (_acc is not SpawnDev.ILGPU.WebGPU.WebGPUAccelerator web) return Task.CompletedTask;
        var group = new KernelSpecialization(WideGroup, null);   // the loads' specialization: the exact shaders they dispatch
        return Task.WhenAll(
            web.PrecompileAsync(new Action<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.StochasticGroupKernel), group),
            web.PrecompileAsync(new Action<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.GreedyGroupKernel), group),
            web.PrecompileAsync(new Action<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int>(Vp8lPredictorGpu.SearchGroupKernel), group),
            web.PrecompileAsync(new Action<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lCrossColorGpu.TransformGroupKernel), group));
    }

    private Vp8lEncoderGpu(Accelerator acc, long[] tables)
    {
        _acc = acc;
        _tables = acc.Allocate1D(tables);
        _dummy = acc.Allocate1D<int>(8);
        var histos = new int[(MaxColorCacheBits + 1) * Vp8lEntropyGpu.HistoInts];
        for (int i = 0; i <= MaxColorCacheBits; i++) histos[i * Vp8lEntropyGpu.HistoInts + Vp8lEntropyGpu.HPaletteCodeBits] = i;
        _cacheHistoTemplate = acc.Allocate1D(histos);
    }

    private async Task LoadKernelsAsync()
    {
        // every load started before any is awaited: a browser compiles the pipelines side by side
        var t0 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Vp8lBackwardRefsGpu.HashInitKernel);
        var t1 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.ChainStartKernel);
        var t2 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ChainKernel);
        var t3 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lBackwardRefsGpu.SearchKernel);
        var t4 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.ExtendKernel);
        var t5 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.Lz77Kernel);
        var t6 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBackwardRefsGpu.RleKernel);
        var t7 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBackwardRefsGpu.Locality2DKernel);
        var t8 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.CountsKernel);
        var t9 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lBoxGpu.WindowKernel);
        var t10 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.BoxSearchKernel);
        var t10b = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lBoxGpu.BoxPickKernel);
        var t11 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lEntropyGpu.StoreRefsKernel);
        var t12 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<long>>(Vp8lEntropyGpu.EstimateBitsKernel);
        var t13 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.CacheWalkKernel);
        var t14 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lCacheGpu.PickKernel);
        var t15 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lCacheGpu.LocalCacheKernel);
        var t16 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lTraceGpu.StoreRefsPlaneKernel);
        var t17 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.CostsInitKernel);
        var t18 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>>(Vp8lTraceGpu.ModelKernel);
        var t19 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<long>, int>(Vp8lTraceGpu.DistanceOnlyKernel);
        var t20 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(Vp8lTraceGpu.TraceBackKernel);
        var t21 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lTraceGpu.FollowPathKernel);
        var t22 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.TileWalkKernel);
        var t23 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ClearOrigKernel);
        var t24 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.TileAddKernel);
        var t25 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.OrigCostKernel);
        var t26 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.CopyAnalyzeKernel);
        var t27 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.AnalyzeEntropyBinKernel);
        var t28 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.BinStartKernel);
        var t29 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lClusterGpu.CombineEntropyBinKernel);
        var t30 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.ImageCostKernel);
        var t31 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.StochasticStartKernel);
        var t32 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int>(Vp8lClusterGpu.CombineDecideKernel);
        // the explicitly grouped kernels load specialized at their launch width: their WGSL is generated (or found precompiled,
        // [PrecompiledKernel(GroupSize = 256)]) at that width, so a dispatch uses it as is and its pipeline can be prebuilt
        var groupSpec = new KernelSpecialization(WideGroup, null);
        var t33 = LoadSpecializedAsync(() => _acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.StochasticGroupKernel, groupSpec));
        var t34 = LoadSpecializedAsync(() => _acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lClusterGpu.GreedyGroupKernel, groupSpec));
        var t35 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lClusterGpu.RemapChooseKernel);
        var t36 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapFixKernel);
        var tCopyUsed = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.CopyUsedKernel);
        var tRemapClear = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapClearKernel);
        var tRemapAdd = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lClusterGpu.RemapAddKernel);
        var t37 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lHuffmanGpu.CreateHuffmanTreeKernel);
        var t38 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.CodeDescKernel);
        var t39 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.CodeDescSharedKernel);
        var t40 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.ClusterInfoKernel);
        var t41 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lStoreGpu.StoreHuffmanCodesKernel);
        var t42 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lStoreGpu.StoreImageToBitMaskKernel);
        var t43 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Vp8lGlueGpu.StoreImageStartKernel);
        var t44 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Vp8lGlueGpu.PutBitsKernel);
        var t45 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.HistoImageKernel);
        var t46 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lAnalyzeGpu.OptimizeSamplingKernel);
        var t47 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int, ArrayView<int>>(Vp8lPaletteGpu.ColorPaletteInsertKernel);
        var t47b = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPaletteGpu.ColorPaletteFinishKernel);
        var t48 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.PaletteSortKernel);
        var t49 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.IdxMapKernel);
        var t50 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.IdxMapSortedKernel);
        var t51 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.CoOccurrenceKernel);
        var t52 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.ApplyPaletteKernel);
        var t53 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPaletteGpu.PaletteDeltasKernel);
        var t54 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int, ArrayView<int>>(Vp8lAnalyzeGpu.HistoKernel);
        var t55 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lAnalyzeGpu.ChooseKernel);
        var t56 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int>(Vp8lAnalyzeGpu.SubtractGreenKernel);
        var t57 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.SearchStartKernel);
        var t58 = LoadSpecializedAsync(() => _acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<long>, ArrayView<int>, int, int>(Vp8lPredictorGpu.SearchGroupKernel, groupSpec));
        var t59 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.ChooseKernel);
        var t60 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.LowEffortModesKernel);
        var t61 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.BestBitsKernel);
        var t62 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lPredictorGpu.CopyStartKernel);
        var t63 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lPredictorGpu.ResidualsParallelKernel);
        var t64 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lPredictorGpu.CopyKernel);
        var t65 = LoadSpecializedAsync(() => _acc.LoadStreamKernel<ArrayView<long>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lCrossColorGpu.TransformGroupKernel, groupSpec));
        var t66 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, ArrayView<int>, int>(Vp8lNearLosslessGpu.PassKernel);
        var t67 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(Vp8lAlphaGpu.WidenKernel);
        var t68 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Vp8lRefsPlanGpu.StartKernel);
        var t69 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.BwCopyWordsKernel);
        var t70 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lGlueGpu.BwCopyStateKernel);
        var t71 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Vp8lGlueGpu.BestStartKernel);
        var t72 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.BestDecideKernel);
        var t73 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.SetHistoBitsKernel);
        var t74 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int, int, ArrayView<int>>(Vp8lRefsPlanGpu.DecideKernel);
        var t75 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.CopyIfKernel);
        var t76 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.TracePlanKernel);
        var t77 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lRefsPlanGpu.TrialJobKernel);
        var t78 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.PutCacheHeaderKernel);
        var t79 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.PutHistoHeaderKernel);
        var t80 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.HistoSubJobKernel);
        var t81 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lGlueGpu.PutBitsGatedKernel);
        var t82 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.NoHuffInfoKernel);
        var t83 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.SubsampleJobKernel);
        var t84 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lGlueGpu.LengthJobKernel);
        var t85 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, ArrayView<int>>(Vp8lContainerGpu.ImportRgbaKernel);
        var t86 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(Vp8lContainerGpu.RiffKernel);
        var t87 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(Vp8lContainerGpu.PayloadKernel);
        var t88 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>>(Vp8lContainerGpu.WriterBytesKernel);
        var t89 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, int, ArrayView<int>, ArrayView<int>>(Vp8lStreamPlanGpu.AnalysisPlanKernel);
        var t90 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int, int, ArrayView<int>,
            ArrayView<int>, ArrayView<int>>(Vp8lStreamPlanGpu.SlotPlanKernel);
        var tGate = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, ArrayView<int>, ArrayView<int>>(Vp8lStreamPlanGpu.GateSlotKernel);
        var t91 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lStreamPlanGpu.GatedCopyKernel);
        var t92 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lGlueGpu.PutBitsFromGatedKernel);
        var t93 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, ArrayView<int>, int>(Vp8lAlphaGpu.FilterToGreenFromKernel);
        var t94 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, ArrayView<int>, int, int>(Vp8lAlphaGpu.HeaderKernel);
        var t95 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, int, ArrayView<int>>(Vp8lAlphaGpu.RawDecideKernel);
        var t96 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, ArrayView<int>>(Vp8lAlphaGpu.RawWordsKernel);
        var t97 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, ArrayView<int>>(Vp8lAlphaGpu.RawStateKernel);
        var t98 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lGlueGpu.BestDecideGatedKernel);
        var t99 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(Vp8lGlueGpu.PutBitsFromKernel);
        var t100 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(Vp8lRefsPlanGpu.TraceChainKernel);
        var t101 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int>(Vp8lRefsPlanGpu.TraceDecideKernel);
        var t102 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(Vp8lRefsPlanGpu.BreakKernel);
        var t103 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lRefsPlanGpu.CacheBitsKernel);
        var t104 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantCountKernel);
        var t105 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<double>, int, int>(Vp8lAlphaGpu.QuantizeKernel);
        var t106 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Vp8lAlphaGpu.QuantRemapKernel);
        var t107 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Vp8lAlphaGpu.FilterToGreenKernel);
        var t108 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Vp8lAlphaGpu.FilterBinsKernel);
        var t109 = _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int, ArrayView<int>>(Vp8lAlphaGpu.FilterPickKernel);
        _hashInit = D(await t0);
        _chainStart = D(await t1);
        _chain = D(await t2);
        _search = D(await t3);
        _extend = D(await t4);
        _lz77 = D(await t5);
        _rle = D(await t6);
        _loc2d = D(await t7);
        _boxCounts = D(await t8);
        _boxWindow = D(await t9);
        _boxSearch = D(await t10);
        _boxPick = D(await t10b);
        _storeRefs = D(await t11);
        _estimate = D(await t12);
        _cacheWalk = D(await t13);
        _cachePick = D(await t14);
        _localCache = D(await t15);
        _tracePlane = D(await t16);
        _traceInit = D(await t17);
        _traceModel = D(await t18);
        _traceDp = D(await t19);
        _traceBack = D(await t20);
        _traceFollow = D(await t21);
        _clWalk = D(await t22);
        _clClear = D(await t23);
        _clAdd = D(await t24);
        _clCost = D(await t25);
        _clCopy = D(await t26);
        _clBin = D(await t27);
        _clBinStart = D(await t28);
        _clCombine = D(await t29);
        _clImageCost = D(await t30);
        _clStochStart = D(await t31);
        _clDecide = D(await t32);
        _clStoch = D(await t33);
        _clGreedy = D(await t34);
        _clRemapChoose = D(await t35);
        _clRemapFix = D(await t36);
        _clCopyUsed = D(await tCopyUsed);
        _clRemapClear = D(await tRemapClear);
        _clRemapAdd = D(await tRemapAdd);
        _huffman = D(await t37);
        _codeDesc = D(await t38);
        _codeDescShared = D(await t39);
        _clusterInfo = D(await t40);
        _storeCodes = D(await t41);
        _storeImage = D(await t42);
        _storeImageStart = D(await t43);
        _putBits = D(await t44);
        _histoImage = D(await t45);
        _optimizeSampling = D(await t46);
        _colorPalette = D(await t47);
        _colorPaletteFinish = D(await t47b);
        _paletteSort = D(await t48);
        _idxMap = D(await t49);
        _idxMapSorted = D(await t50);
        _cooc = D(await t51);
        _applyPalette = D(await t52);
        _paletteDeltas = D(await t53);
        _anHisto = D(await t54);
        _anChoose = D(await t55);
        _subtractGreen = D(await t56);
        _prSearchStart = D(await t57);
        _prSearch = D(await t58);
        _prChoose = D(await t59);
        _prLow = D(await t60);
        _prBits = D(await t61);
        _prCopyStart = D(await t62);
        _prResiduals = D(await t63);
        _prCopy = D(await t64);
        _crossColor = D(await t65);
        _nearLossless = D(await t66);
        _widen = D(await t67);
        _planStart = D(await t68);
        _bwCopyWords = D(await t69);
        _bwCopyState = D(await t70);
        _bestStart = D(await t71);
        _bestDecide = D(await t72);
        _setHistoBits = D(await t73);
        _planDecide = D(await t74);
        _planCopyIf = D(await t75);
        _planTrace = D(await t76);
        _trialJob = D(await t77);
        _putCacheHeader = D(await t78);
        _putHistoHeader = D(await t79);
        _histoSubJob = D(await t80);
        _putBitsGated = D(await t81);
        _noHuffInfo = D(await t82);
        _subsampleJob = D(await t83);
        _lengthJob = D(await t84);
        _importRgba = D(await t85);
        _riff = D(await t86);
        _payload = D(await t87);
        _writerBytes = D(await t88);
        _analysisPlan = D(await t89);
        _slotPlan = D(await t90);
        _gateSlot = D(await tGate);
        _gatedCopy = D(await t91);
        _putBitsFromGated = D(await t92);
        _filterToGreenFrom = D(await t93);
        _alphHeader = D(await t94);
        _alphRawDecide = D(await t95);
        _alphRawWords = D(await t96);
        _alphRawState = D(await t97);
        _bestDecideGated = D(await t98);
        _putBitsFrom = D(await t99);
        _planChain = D(await t100);
        _planTraceDecide = D(await t101);
        _planBreak = D(await t102);
        _planCacheBits = D(await t103);
        _quantCount = D(await t104);
        _quantize = D(await t105);
        _quantRemap = D(await t106);
        _filterToGreen = D(await t107);
        _filterBins = D(await t108);
        _filterPick = D(await t109);
    }

    public void Dispose()
    {
        foreach (var d in _arena) d.Dispose();
        _arena.Clear();
        foreach (var b in _arenaInts) b.Dispose();
        _arenaInts.Clear();
        foreach (var free in _pool.Values) foreach (var e in free) e.Buffer.Dispose();
        _pool.Clear();
        _tables.Dispose();
        _dummy.Dispose();
        _cacheHistoTemplate.Dispose();
    }

    // ------------------------------------------------------------------ buffers

    private Buf Alloc(int n)
    {
        n = Math.Max(1, n);
        Buf b;
        if (_pool.TryGetValue(n, out var free) && free.Count > 0) b = free.Pop().Buffer;
        else b = _acc.Allocate1D<int>(n);
        Op(() => b.MemSetToZero());
        _arenaInts.Add(b);
        return b;
    }

    /// <summary>
    /// The int buffers of finished encodes, by exact length, for the next encodes (Alloc): a 512x352 ALPH plane allocated
    /// 776 buffers, each a createBuffer / destroy in a browser. Zeroed when taken, as a new one was; a buffer no encode took
    /// for <see cref="PoolKeepEncodes"/> encodes is released (sizes change with the picture: animation candidates).
    /// </summary>
    private readonly Dictionary<int, Stack<(Buf Buffer, int Encode)>> _pool = new();
    private readonly List<Buf> _arenaInts = new();
    private int _encodeCount;
    private const int PoolKeepEncodes = 8;

    /// <summary>Back to the pool: this encode's int buffers; then the pooled buffers idle for PoolKeepEncodes encodes go.</summary>
    private void ReturnArenaInts()
    {
        _encodeCount++;
        foreach (var b in _arenaInts)
        {
            int n = (int)b.Length;
            if (!_pool.TryGetValue(n, out var free)) _pool[n] = free = new Stack<(Buf, int)>();
            free.Push((b, _encodeCount));
        }
        _arenaInts.Clear();
        List<int>? empty = null;
        foreach (var (n, free) in _pool)
        {
            if (free.Count == 0) { (empty ??= new()).Add(n); continue; }
            var keep = new List<(Buf, int)>(free.Count);
            foreach (var e in free)   // newest first
                if (e.Encode > _encodeCount - PoolKeepEncodes) keep.Add(e); else e.Buffer.Dispose();
            if (keep.Count == free.Count) continue;
            free.Clear();
            for (int k = keep.Count - 1; k >= 0; k--) free.Push(keep[k]);   // the newest back on top
            if (free.Count == 0) (empty ??= new()).Add(n);
        }
        if (empty != null) foreach (int n in empty) _pool.Remove(n);
    }

    /// <summary>A buffer holding a copy of <paramref name="template"/> (its length): one device copy, no memset.</summary>
    private Buf AllocCopy(Buf template)
    {
        int n = (int)template.Length;
        Buf b;
        if (_pool.TryGetValue(n, out var free) && free.Count > 0) b = free.Pop().Buffer;
        else b = _acc.Allocate1D<int>(n);
        Op(() => template.View.CopyTo(b.View));
        _arenaInts.Add(b);
        return b;
    }

    /// <summary>A picture buffer: n pixels and 8 zero ints after (FindMatchLength may look one past the end).</summary>
    private Buf AllocImage(int n) => Alloc(n + 8);

    private void FreeArena()
    {
        _acc.Synchronize();
        LastArenaBuffers = _arena.Count + _arenaInts.Count;
        foreach (var d in _arena) d.Dispose();
        _arena.Clear();
        ReturnArenaInts();
    }

    /// <summary>The first int of a buffer, awaited (no blocking wait: the browser backends).</summary>
    private async Task<int> ReadAsync(Buf b)
    {
        await _acc.SynchronizeAsync();
        var a = await b.CopyToHostAsync();
        return a[0];
    }

    /// <summary>Diagnostics: the device buffers the last encode allocated (FreeArena / FreeArenaAsync).</summary>
    internal static int LastArenaBuffers;

    /// <summary>FreeArena without blocking: the queue drains (awaited) before the buffers go.</summary>
    private async Task FreeArenaAsync()
    {
        await _acc.SynchronizeAsync();
        LastArenaBuffers = _arena.Count + _arenaInts.Count;
        foreach (var d in _arena) d.Dispose();
        _arena.Clear();
        ReturnArenaInts();
    }

    private int Read(Buf b, int i)
    {
        _acc.Synchronize();
        return b.View.SubView(i, 1).GetAsArray1D()[0];
    }

    private void Write(Buf b, int i, params int[] v) => Op(() => b.View.SubView(i, v.Length).CopyFromCPU(v));

    private void Copy(Buf src, Buf dst, int n)
    {
        if (n <= 0) return;
        Op(() => src.View.SubView(0, n).CopyTo(dst.View.SubView(0, n)));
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
            for (int k = 0; k <= size / S(500) + 1; k++) _chain(1, argb.View, job.View, chain.View, hash.View, st.View, S(500));
            Heavy(() =>
            {
                for (int first = 0; first < size - 2; first += S(2048))
                    _search(Math.Min(S(2048), size - 2 - first), argb.View, job.View, chain.View, found.View, quality, lowEffort ? 1 : 0, first);
            });
            Write(st, 0, -1, 0, 0, 0);
            for (int k = 0; k <= size / S(700) + 1; k++) _extend(1, argb.View, job.View, found.View, ol.View, st.View, S(700));
            return ol;
        });
    }

    private void Lz77(Buf argb, Buf job, int pix, Buf ol, Refs dst)
    {
        Stage("lz77", () =>
        {
            var st = Alloc(Vp8lBackwardRefsGpu.StateInts);
            Write(st, 0, 0, 0, 0, -1);
            for (int k = 0; k <= pix / S(300) + 1; k++) _lz77(1, argb.View, job.View, ol.View, dst.Buf.View, st.View, S(300));
        });
    }

    private void Rle(Buf argb, Buf job, int pix, Refs dst)
    {
        Stage("rle", () =>
        {
            var st = Alloc(Vp8lBackwardRefsGpu.StateInts);
            for (int k = 0; k <= pix / S(300) + 1; k++) _rle(1, argb.View, job.View, dst.Buf.View, st.View, S(300));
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
            for (int k = 0; k <= pix / S(400) + 1; k++) _boxCounts(1, argb.View, job.View, counts.View, st.View, S(400));
            _boxWindow(1, job.View, win.View);
            // the search per position in parallel, then libwebp's serial choice (O(1) a position: budgeted like the cache walks)
            var cand = Alloc(Vp8lBoxGpu.CandInts(pix));
            Heavy(() =>
            {
                for (int first = 0; first < pix; first += S(2048))
                    _boxSearch(Math.Min(S(2048), pix - first), argb.View, job.View, olBest.View, counts.View, win.View, cand.View, first);
            });
            Write(st, 0, 1, -1, -1, 0);
            for (int k = 0; k <= pix / CacheLaunchPixels + 1; k++) _boxPick(1, job.View, cand.View, boxOl.View, st.View, CacheLaunchPixels);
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
    /// <summary>CalculateBestCacheSize with its largest cache bits from the cache job (0 at quality &lt;= 25): the bits stay on the device.</summary>
    private Buf BestCacheSizeDev(Buf argb, Buf cacheJob, Refs r)
    {
        return Stage("cache size", () =>
        {
            const int n = MaxColorCacheBits + 1;
            var bits = Alloc(1);
            var histos = AllocCopy(_cacheHistoTemplate);
            var caches = Alloc(2 << MaxColorCacheBits);
            var walk = Alloc(Vp8lCacheGpu.WalkInts * n);
            var est = _acc.Allocate1D<long>(n);
            _arena.Add(est);
            // launches by pixels (r.Cap >= the pixel count), not references: a few hundred references need no thousands of launches
            for (int k = 0; k <= r.Cap / CacheLaunchPixels + 1; k++)
                _cacheWalk(n, argb.View, r.Buf.View, cacheJob.View, histos.View, caches.View, walk.View, CacheLaunchPixels);
            _estimate(n, _tables.View, histos.View, est.View);
            _cachePick(1, est.View, cacheJob.View, bits.View);
            return bits;
        });
    }

    /// <summary>
    /// The one-thread stages' per-launch budgets (positions, references, histograms) times this (bench:
    /// VP8L_LAUNCH_SCALE): their per-item work is tiny, so launch overhead dominated (RTX 4070, blocks8 ALPH: m4 358 ->
    /// 216 ms at 4, 181 at 16). The group kernels (predictor search, cross color, stochastic clustering), the predictor's
    /// row copy and the cache walks scale too. A browser pays per operation, so the count matters most there (CUDA, 512x352
    /// ALPH m4, recorded + paced: 6199 operations at 8, 4285 at 16, 3323 at 32, 2845 at 64; 201 / 187 / 181 / 180 ms, the
    /// same bytes). 32: a launch averages ~0.15 ms on an RTX 4070, so a flushed batch of ReplayFlushEvery (256) stays far
    /// below the OS watchdog's 2 s even on a GPU ten times slower. An average says nothing of the longest: the group kernels' budgets are for ~60 ms a launch
    /// on an RX 590 (where they had taken up to 951), and <see cref="Heavy"/> counts them as more than one.
    /// </summary>
    public static int LaunchScale { get; set; } = 32;

    private static int S(int n) => n * LaunchScale;

    /// <summary>Pixels a cache walk launch consumes (whole references): 1024 times <see cref="LaunchScale"/>.</summary>
    private static int CacheLaunchPixels => 1024 * LaunchScale;

    private void LocalCacheDev(Buf argb, Refs r, Buf bits)
    {
        Stage("local cache", () =>
        {
            var cache = Alloc(1 << MaxColorCacheBits);
            var st = Alloc(2);
            for (int k = 0; k <= r.Cap / CacheLaunchPixels + 1; k++)
                _localCache(1, argb.View, r.Buf.View, bits.View, cache.View, st.View, CacheLaunchPixels);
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
            for (int k = 0; k <= pix / S(211); k++) _traceDp(1, argb.View, job.View, ol.View, ib.View, lb.View, S(211));
            // the back walk and the follow cover the path by pixels (a path of few long matches: few launches)
            for (int k = 0; k <= pix / CacheLaunchPixels + 1; k++) _traceBack(1, ib.View, CacheLaunchPixels);
            Op(() => ib.View.SubView(Vp8lTraceGpu.Cc, 1024).MemSetToZero());
            for (int k = 0; k <= pix / CacheLaunchPixels + 1; k++) _traceFollow(1, argb.View, job.View, ol.View, ib.View, dst.Buf.View, CacheLaunchPixels);
        });
    }

    /// <summary>VP8LGetBackwardReferences: refs[0] (with the cache), refs[1] (without, when doNoCache); the cache bits.</summary>
    private Buf GetBackwardReferences(Buf job, int pix, Buf argb, int quality, bool lowEffort, int lz77TypesToTry, Buf cacheJob,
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
                    bits = BestCacheSizeDev(argb, cacheJob, refsTmp);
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
                for (int k = 0; k <= refs.Cap / S(200); k++) _clWalk(1, refs.Buf.View, job.View, dW.View, S(200));
                _clClear(raw, job.View, dW.View);
                _clAdd(refs.Cap, refs.Buf.View, job.View, dW.View);
                _clCost(raw, _tables.View, job.View, dW.View);
                _clCopy(1, job.View, dW.View, lowEffort ? 1 : 0);
                _clCopyUsed(raw, job.View, dW.View);
                _clDecide(1, dW.View, quality, lowEffort ? 1 : 0);
            });
            // libwebp's entropy_combine branch on the device (the kernels read the decision)
            Stage("cluster combine bin", () =>
            {
                _clBin(1, job.View, dW.View, lowEffort ? 1 : 0);
                _clBinStart(64, job.View, dW.View);
                Heavy(() =>
                {
                    for (int k = 0; k <= raw / S(3) + 1; k++)
                        _clCombine(1, _tables.View, job.View, dW.View, quality, lowEffort ? 1 : 0, S(3));
                });
                if (lowEffort) _clImageCost(raw, _tables.View, job.View, dW.View);
            });
            int sizeBefore = Timing ? dW.View.SubView(Vp8lClusterGpu.StatImageSize, 1).GetAsArray1D()[0] : 0;
            Stage("cluster stoch+greedy", () =>
            {
                int thresholdSize = (int)(1 + Vp8lEntropyGpu.DivRound((long)quality * quality * quality * (100 - 1), 100 * 100 * 100));
                _clStochStart(1, dW.View, thresholdSize, lowEffort ? 1 : 0);
                var cand = Alloc(Vp8lClusterGpu.CandBufferInts(raw));
                int group = WideGroup;
                Heavy(() =>
                {
                    for (int k = Vp8lClusterGpu.StochasticLaunches(raw, S(5), group); k > 0; k--)
                        _clStoch(new KernelConfig(1, group), _tables.View, job.View, dW.View, cand.View, S(5));
                    // the greedy combine starts with at most thresholdSize histograms (StochasticStartKernel, StochasticGroupKernel)
                    for (int k = Vp8lClusterGpu.GreedyLaunches(Math.Min(raw, thresholdSize), S(512)); k > 0; k--)
                        _clGreedy(new KernelConfig(1, group), _tables.View, job.View, dW.View, cand.View, S(512));
                });
            });
            if (Timing)
            {
                var stat = dW.View.SubView(0, 16).GetAsArray1D();
                ClusterStats.Add((sizeBefore, stat[Vp8lClusterGpu.StatImageSize], stat[Vp8lClusterGpu.StatIter], stat[Vp8lClusterGpu.StatOuterIters]));
            }
            Stage("cluster remap", () =>
            {
                Heavy(() =>
                {
                    for (int first = 0; first < raw; first += S(2)) _clRemapChoose(raw, _tables.View, job.View, dW.View, first, S(2));
                });
                _clRemapFix(1, job.View, dW.View);
                _clRemapClear(raw, job.View, dW.View);
                _clRemapAdd(raw, job.View, dW.View);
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
            if (ReferenceEquals(ptrs, hist)) _codeDescShared(count, info.View, hist.View, hdesc.View, cdesc.View, slots);
            else _codeDesc(count, ptrs.View, info.View, hist.View, hdesc.View, cdesc.View, slots);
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
            // refs.Cap is the most pixels: each launch but the last covers CacheLaunchPixels or more
            for (int k = 0; k <= refs.Cap / CacheLaunchPixels + 1; k++)
                _storeImage(1, refs.Buf.View, job.View, symbols.View, c.CDesc.View, c.Lengths.View, c.Codes.View,
                    bw.Words.View, bw.State.View, CacheLaunchPixels);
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
        var plan = GetBackwardReferences(job, pix, argb, quality, false, kLZ77Standard | kLZ77RLE, MakeJob(0, 0), false, hashChain, refs);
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
    private void EncodeImageInternal(Bw bw, Buf argb, Buf mainJob, Buf cacheJob, Buf boxJob, Buf slot, int pix, int rawMax, int quality,
        bool lowEffort, (int Lz77, bool DoNoCache)[] subConfigs)
    {
        var imgJob = mainJob;
        // the best-of on the device: the prefix, the best trial and its size never come back to the host
        var best = NewBest();
        var bwInit = NewBw();
        BwCopyDev(bw, bwInit, best, Vp8lGlueGpu.BestOn);
        var bwBest = NewBw();
        var hashChain = HashChainFill(argb, imgJob, pix, quality, lowEffort);
        var refsArray = new[] { NewRefs(pix), NewRefs(pix), NewRefs(pix) };
        for (int si = 0; si < subConfigs.Length; si++)
        {
            var sub = subConfigs[si];
            // the box sub-config runs only with a palette of at most 16 colors: its job is 0 x 0 and its trials do not count otherwise
            var subJob0 = si == 0 ? imgJob : boxJob;
            var plan = GetBackwardReferences(subJob0, pix, argb, quality, lowEffort, sub.Lz77, cacheJob, sub.DoNoCache, hashChain, refsArray);
            for (int iCache = 0; iCache < (sub.DoNoCache ? 2 : 1); ++iCache)
            {
                // libwebp skips the no-cache trial when the chosen cache bits are 0; it would write the same bytes as the
                // first trial (same refs after libwebp's break, same cache bits), which never wins a strict <: run it anyway
                BwCopyDev(bwInit, bw, best, Vp8lGlueGpu.BestOn);
                var trialJob = Alloc(Vp8lJob.Ints);
                _trialJob(1, plan.View, subJob0.View, iCache, trialJob.View);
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
                if (si == 0) KeepIfSmaller(bw, bwBest, best);
                else
                {
                    _bestDecideGated(1, bw.State.View, best.View, slot.View, Vp8lStreamPlanGpu.SBox, ~0);
                    BwCopyDev(bw, bwBest, best, Vp8lGlueGpu.BestFlag);
                }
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
            var picInts = picture.Select(v => (int)v).ToArray();
            Op(() => picArgb.View.SubView(0, pix).CopyFromCPU(picInts));
            EncodeStreamCore(bw, picArgb, width, height, qualityF, method, nearLossless, exact);
            return BwBytes(bw);
        }
        finally
        {
            FreeArena();
        }
    }

    /// <summary>
    /// libwebp's lossless still (WebPEncode with config->lossless = 1: the import, the transparent-pixel replacement
    /// without exact, VP8LEncodeImage's header, VP8LEncodeStream, the RIFF container), from RGBA bytes on the device into
    /// output (its capacity at least the file's length); returns the file's length, the one value read back.
    /// </summary>
    public int EncodeStill(ArrayView<byte> rgba, int width, int height, float quality, int method, int nearLossless, bool exact,
        ArrayView<byte> output)
    {
        try
        {
            return Read(LaunchStill(rgba, width, height, quality, method, nearLossless, exact, output), 0);
        }
        finally
        {
            FreeArena();
        }
    }

    /// <summary>EncodeStill without blocking (the browser backends): the same launches, an awaited readback of the length.</summary>
    public async Task<int> EncodeStillAsync(ArrayView<byte> rgba, int width, int height, float quality, int method, int nearLossless,
        bool exact, ArrayView<byte> output)
    {
        try
        {
            BeginRecording();
            var len = LaunchStill(rgba, width, height, quality, method, nearLossless, exact, output);
            await ReplayRecordedAsync();
            return await ReadAsync(len);
        }
        finally
        {
            _recording = null;
            _markers = null;
            await FreeArenaAsync();
        }
    }

    /// <summary>EncodeStill's launches: returns the 1-int buffer the file's length lands in.</summary>
    private Buf LaunchStill(ArrayView<byte> rgba, int width, int height, float quality, int method, int nearLossless, bool exact,
        ArrayView<byte> output)
    {
        var bw = LaunchStillStream(rgba, width, height, quality, method, nearLossless, exact);
        var outLen = Alloc(1);
        _riff((int)((output.Length + 3) / 4), bw.Words.View, bw.State.View, output, outLen.View);
        return outLen;
    }

    /// <summary>
    /// The VP8L payload (VP8LEncodeStream with the 0x2f signature) of a still at meta[PayloadStart] of WebPLosslessEncoderGpu's
    /// file layout, for its container kernels (Vp8lContainerGpu.PayloadKernel). Nothing is read back.
    /// </summary>
    internal async Task EncodeStillPayloadAsync(ArrayView<byte> rgba, int width, int height, float quality, int method, int nearLossless,
        bool exact, ArrayView<byte> output, ArrayView<int> meta)
    {
        try
        {
            BeginRecording();
            var bw = LaunchStillStream(rgba, width, height, quality, method, nearLossless, exact);
            _payload((int)((output.Length + 3) / 4), bw.Words.View, bw.State.View, output, meta);
            await ReplayRecordedAsync();
        }
        finally
        {
            _recording = null;
            _markers = null;
            await FreeArenaAsync();
        }
    }

    /// <summary>VP8LEncodeStream of a still (WriteImageSize, WriteRealAlphaAndVersion, the image) into a new bit writer.</summary>
    private Bw LaunchStillStream(ArrayView<byte> rgba, int width, int height, float quality, int method, int nearLossless, bool exact)
    {
        {
            int pix = width * height;
            _bwWords = 8 * pix + (1 << 16);
            var bw = NewBw();
            var argb = AllocImage(pix);
            var flags = Alloc(1);
            _importRgba(pix, rgba, argb.View, exact ? 1 : 0, flags.View);
            // WriteImageSize, WriteRealAlphaAndVersion
            PutBits(bw, width - 1, 14);
            PutBits(bw, height - 1, 14);
            _putBitsFrom(1, bw.Words.View, bw.State.View, flags.View, 0, 0, 1);
            PutBits(bw, 0, 3);
            EncodeStreamCore(bw, argb, width, height, quality, method, nearLossless, exact);
            return bw;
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
            var bytes = _acc.Allocate1D(plane);
            _arena.Add(bytes);
            return BwBytes(EncodeAlphCore(bytes.View, width, height, effort, alphaQuality, alphaFiltering, alphaCompression));
        }
        finally
        {
            FreeArena();
        }
    }

    /// <summary>
    /// libwebp's ALPH payload from an alpha plane on the device into output (its capacity at least 1 + width x height);
    /// returns the payload's length, the one value read back.
    /// </summary>
    public int EncodeAlph(ArrayView<byte> plane, int width, int height, int effort, int alphaQuality, int alphaFiltering, int alphaCompression,
        ArrayView<byte> output)
    {
        try
        {
            return Read(LaunchAlph(plane, width, height, effort, alphaQuality, alphaFiltering, alphaCompression, output), 0);
        }
        finally
        {
            FreeArena();
        }
    }

    /// <summary>EncodeAlph (device) without blocking (the browser backends).</summary>
    public async Task<int> EncodeAlphAsync(ArrayView<byte> plane, int width, int height, int effort, int alphaQuality, int alphaFiltering,
        int alphaCompression, ArrayView<byte> output)
    {
        try
        {
            BeginRecording();
            var len = LaunchAlph(plane, width, height, effort, alphaQuality, alphaFiltering, alphaCompression, output);
            await ReplayRecordedAsync();
            return await ReadAsync(len);
        }
        finally
        {
            _recording = null;
            _markers = null;
            await FreeArenaAsync();
        }
    }

    private Buf LaunchAlph(ArrayView<byte> plane, int width, int height, int effort, int alphaQuality, int alphaFiltering, int alphaCompression,
        ArrayView<byte> output)
    {
        var bw = EncodeAlphCore(plane, width, height, effort, alphaQuality, alphaFiltering, alphaCompression);
        var outLen = Alloc(1);
        _writerBytes((int)((output.Length + 3) / 4), bw.Words.View, bw.State.View, output, outLen.View);
        return outLen;
    }

    /// <summary>EncodeAlpha / ApplyFiltersAndEncode on a device plane: the best trial's writer (the payload).</summary>
    private Bw EncodeAlphCore(ArrayView<byte> plane, int width, int height, int effort, int alphaQuality, int alphaFiltering, int alphaCompression)
    {
        {
            int n = width * height;
            _bwWords = 8 * n + (1 << 16);
            const int FilterNone = 0, FilterFast = 1, FilterBest = 2;
            int filter = alphaFiltering == 0 ? FilterNone : alphaFiltering == 1 ? FilterFast : FilterBest;
            if (alphaCompression == 0) filter = FilterNone;   // filtering makes no impact on the raw size
            var p = Alloc(n);
            _widen(n, plane, p.View);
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
            // GetFilterMap: fast on the device (the map: bit f = try filter f), none / best fixed by the config
            var map = Alloc(1);
            if (filter == FilterFast)
            {
                var bins = Alloc(Vp8lAlphaGpu.FilterBinsInts);
                _filterBins(Vp8lAlphaGpu.FilterSampleRows(height) + height, p.View, bins.View, width, height);
                _filterPick(1, bins.View, effort, map.View);
            }
            else Write(map, 0, filter == FilterNone ? 1 : 15);
            // ApplyFiltersAndEncode's trials in libwebp's order, kept on the device (strict <). FAST's map holds none (bit 0)
            // and / or its chosen filter: the none trial runs only when bit 0 is set, the chosen one (the map's highest bit)
            // only when a filter other than none is set; libwebp encodes each filter of the map once, so the trial it does
            // not run is gated off on the device (its stream does no work: a 2-color plane's map is none alone).
            var trials = new List<(int Fixed, int Mask)>();
            if (filter == FilterFast)
            {
                trials.Add((0, 1));
                trials.Add((-1, ~1));
            }
            else if (filter == FilterNone) trials.Add((0, ~0));
            else for (int f = 0; f < 4; f++) trials.Add((f, ~0));
            var best = NewBest();
            var bestBw = NewBw();
            var raw = Alloc(1);
            float quality = (!reduceLevels && effort == 6) ? 100f : 8f * effort;
            foreach (var (fixedFilter, mask) in trials)
            {
                // EncodeAlphaInternal: the filter, the header byte, the VP8L stream, the raw fallback
                var argb = AllocImage(n);
                var filtered = Alloc(n);
                Stage("alpha filter", () => _filterToGreenFrom(n, p.View, argb.View, filtered.View, width, map.View, fixedFilter));
                var bw = NewBw();
                _alphHeader(1, bw.Words.View, bw.State.View, alphaCompression != 0 ? 1 : 0, map.View, fixedFilter, reduceLevels ? 1 : 0);
                if (alphaCompression != 0) EncodeStreamCore(bw, argb, width, height, quality, effort, 100, true, map, mask);
                _alphRawDecide(1, bw.State.View, n, alphaCompression == 0 ? 1 : 0, raw.View);
                _alphRawWords(_bwWords, filtered.View, bw.Words.View, bw.State.View, n, raw.View);
                _alphRawState(1, bw.State.View, n, raw.View);
                _bestDecideGated(1, bw.State.View, best.View, map.View, 0, mask);
                BwCopyDev(bw, bestBw, best, Vp8lGlueGpu.BestFlag);
            }
            return bestBw;
        }
    }

    /// <summary>
    /// VP8LEncodeStream after the header: EncoderAnalyze and EncodeStreamHook with every decision on the device
    /// (Vp8lStreamPlanGpu): the host launches the most crunch configs this config can produce, in libwebp's order, each
    /// gated by its slot plan; the best is kept on the device.
    /// </summary>
    private void EncodeStreamCore(Bw bw, Buf picArgb, int width, int height, float qualityF, int method, int nearLossless, bool exact,
        Buf? gate = null, int gateMask = ~0)
    {
        int pix = width * height;
        bool lowEffort = method == 0;
        int quality = (int)qualityF;
        // ---- EncoderAnalyze
        var pal = Alloc(Vp8lPaletteGpu.PalInts);
        var palScratch = Alloc(2048);
        Stage("color palette", () =>
        {
            // GetColorPalette in parallel (Vp8lPaletteGpu.ColorPaletteInsertKernel): one thread over a 1344x960 plane took ~87 ms
            _colorPalette(Vp8lPaletteGpu.PalThreads, picArgb.View, width, height, width, palScratch.View);
            _colorPaletteFinish(1, palScratch.View, pal.View);
        });
        var picture = Alloc(Vp8lStreamPlanGpu.PictureInts);
        var anJob = Alloc(Vp8lJob.Ints);
        _analysisPlan(1, pal.View, width, height, method, picture.View, anJob.View);
        var res = Alloc(Vp8lAnalyzeGpu.ResultInts);
        if (!lowEffort)
        {
            var histo = Alloc(Vp8lAnalyzeGpu.HistoInts);
            Stage("analyze entropy", () =>
            {
                _anHisto(pix, picArgb.View, width, height, width, histo.View);
                _anChoose(1, _tables.View, histo.View, pal.View, anJob.View, res.View);
            });
        }
        // the slots: the most crunch configs libwebp can try for this config, in its order
        var slots = new List<(int Kind, int Fixed, int Sorting)>();
        bool doNoCache = false;
        if (lowEffort) slots.Add((Vp8lStreamPlanGpu.KindLowEffort, 0, kSortedDefault));
        else if (method == 6 && qualityF == 100)
        {
            doNoCache = true;
            for (int i = 0; i < kNumEntropyIx; ++i)
            {
                if (i == kPalette || i == kPaletteAndSpatial)
                {
                    slots.Add((Vp8lStreamPlanGpu.KindFixed, i, kMinimizeDelta));
                    slots.Add((Vp8lStreamPlanGpu.KindFixed, i, kModifiedZeng));
                }
                else slots.Add((Vp8lStreamPlanGpu.KindFixed, i, kUnusedPalette));
            }
        }
        else
        {
            slots.Add((Vp8lStreamPlanGpu.KindAnalyzed, 0, kMinimizeDelta));
            if (qualityF >= 75 && method == 5)
            {
                doNoCache = true;
                slots.Add((Vp8lStreamPlanGpu.KindM5Second, kPaletteAndSpatial, kMinimizeDelta));
            }
        }
        var subConfigs = lowEffort
            ? new[] { (kLZ77Standard | kLZ77RLE, doNoCache) }
            : new[] { (kLZ77Standard | kLZ77RLE, doNoCache), (kLZ77Box, doNoCache) };
        // the worst cases: the histogram image at the smaller histo bits; the transforms' images at 2 bits
        int hbA = Vp8lAnalyzeGpu.HistoBits(method, true, width, height), hbB = Vp8lAnalyzeGpu.HistoBits(method, false, width, height);
        int rawMax = Math.Max(Sub(width, hbA) * Sub(height, hbA), Sub(width, hbB) * Sub(height, hbB));
        int tileMax = Sub(width, 2) * Sub(height, 2);
        // cross color's bits are the picture's transform bits (from whether the PICTURE has a palette): the larger extent
        int crossBitsA = Vp8lAnalyzeGpu.TransformBits(method, hbA), crossBitsB = Vp8lAnalyzeGpu.TransformBits(method, hbB);
        int crossTiles = Math.Max(Sub(width, crossBitsA) * Sub(height, crossBitsA), Sub(width, crossBitsB) * Sub(height, crossBitsB));
        var zeros = Alloc(pix);

        // ---- EncodeStreamHook
        var best = NewBest();
        var bwInit = NewBw();
        BwCopyDev(bw, bwInit, best, Vp8lGlueGpu.BestOn);
        var bwBest = NewBw();
        var state = Alloc(Vp8lStreamPlanGpu.StateInts);
        var argb = AllocImage(pix);
        var nlTmp = AllocImage(pix);
        var cooc = Alloc(256 * 256);
        var sortScratch = Alloc(768);
        foreach (var (kind, fixedIdx, sorting) in slots)
        {
            var slot = Alloc(Vp8lStreamPlanGpu.SlotInts);
            var jobs = Alloc(Vp8lStreamPlanGpu.JobsInts);
            _slotPlan(1, picture.View, res.View, kind, fixedIdx, sorting, method, quality, nearLossless, width, height, state.View, slot.View,
                jobs.View);
            // a stream libwebp does not encode (gate[0] & gateMask == 0): every slot inactive, so its launches do nothing
            if (gate != null) _gateSlot(1, gate.View, gateMask, slot.View, jobs.View);
            // the slot's job records, split into their own buffers on the device
            Buf JobOf(int at)
            {
                var j = Alloc(Vp8lJob.Ints);
                Op(() => jobs.View.SubView(at, Vp8lJob.Ints).CopyTo(j.View.SubView(0, Vp8lJob.Ints)));
                return j;
            }
            var mainJob = JobOf(Vp8lStreamPlanGpu.JobMain);
            var cacheJob = JobOf(Vp8lStreamPlanGpu.JobCache);
            var predJob = JobOf(Vp8lStreamPlanGpu.JobPred);
            var crossJob = JobOf(Vp8lStreamPlanGpu.JobCross);
            var sgJob = JobOf(Vp8lStreamPlanGpu.JobSubGreen);
            var palJob = JobOf(Vp8lStreamPlanGpu.JobPalette);
            // VP8ApplyNearLossless (when the slot needs it and argb does not hold it yet): limit bits down to 1, into argb
            if (nearLossless < 100)
            {
                int limitBits = NearLosslessBits(nearLossless);
                Buf src = picArgb, dst = (limitBits % 2 == 1) ? argb : nlTmp;
                Stage("near-lossless", () =>
                {
                    for (int bits = limitBits; bits >= 1; bits--)
                    {
                        _nearLossless(pix, src.View, dst.View, width, height, bits, slot.View, Vp8lStreamPlanGpu.SApplyNearLossless);
                        src = dst;
                        dst = (dst == argb) ? nlTmp : argb;
                    }
                });
            }
            // the palette: PaletteSort (enc->palette persists across the configs), EncodePalette, MapImageFromPalette
            Stage("palette sort", () =>
            {
                if (sorting == kModifiedZeng)
                {
                    Op(() => cooc.MemSetToZero());
                    _idxMapSorted(256, pal.View, slot.View, Vp8lStreamPlanGpu.SZeng);
                    _cooc(pix, picArgb.View, width, height, pal.View, cooc.View, slot.View, Vp8lStreamPlanGpu.SZeng);
                }
                _paletteSort(1, sorting == kUnusedPalette ? kSortedDefault : sorting, pal.View, cooc.View, sortScratch.View, slot.View,
                    Vp8lStreamPlanGpu.SUsePalette);
                _idxMap(256, pal.View, slot.View, Vp8lStreamPlanGpu.SUsePalette);
            });
            var tmpPalette = AllocImage(MaxPaletteSize);
            var encLen = Alloc(1);
            _paletteDeltas(1, pal.View, tmpPalette.View, encLen.View, slot.View, Vp8lStreamPlanGpu.SUsePalette);
            _putBitsGated(1, bw.Words.View, bw.State.View, palJob.View, 1, 1);
            _putBitsGated(1, bw.Words.View, bw.State.View, palJob.View, 3, 2);
            _putBitsFromGated(1, bw.Words.View, bw.State.View, palJob.View, encLen.View, 0, -1, 8);   // encoded_palette_size - 1
            var palSubJob = Alloc(Vp8lJob.Ints);
            _lengthJob(1, encLen.View, palSubJob.View);
            EncodeImageNoHuffman(bw, tmpPalette, palSubJob, MaxPaletteSize, 20, lowEffort);
            Stage("apply palette", () =>
            {
                _gatedCopy(pix, zeros.View, argb.View, slot.View, Vp8lStreamPlanGpu.SUsePalette, pix);   // the packed image's tail stays 0
                _applyPalette(pix, picArgb.View, width, height, pal.View, argb.View, slot.View, Vp8lStreamPlanGpu.SUsePalette);
            });
            // MakeInputImageCopy
            _gatedCopy(pix, picArgb.View, argb.View, slot.View, Vp8lStreamPlanGpu.SCopyInput, pix);
            // ApplySubtractGreen
            _putBitsGated(1, bw.Words.View, bw.State.View, sgJob.View, 1, 1);
            _putBitsGated(1, bw.Words.View, bw.State.View, sgJob.View, 2, 2);
            Stage("subtract green", () => _subtractGreen(pix, argb.View, slot.View, Vp8lStreamPlanGpu.SUseSubGreen));
            // ApplyPredictFilter (its job is 0 x 0 when the slot does not predict)
            {
                var image = AllocImage(tileMax);
                var bestBits = Stage("predictor", () =>
                {
                    var l = new Vp8lPredictorGpu.Layout(width, height, 2, MaxTransformBits);
                    var pw = Alloc(l.Ints);
                    var costs = _acc.Allocate1D<long>(Vp8lPredictorGpu.SearchCostsLongs);
                    _arena.Add(costs);
                    if (lowEffort) _prLow(tileMax, image.View, pw.View, predJob.View);
                    else
                    {
                        _prSearchStart(1, pw.View, predJob.View);
                        Heavy(() =>
                        {
                            for (int k = Vp8lPredictorGpu.SearchLaunches(width, height, S(208), MaxTransformBits); k > 0; k--)
                                _prSearch(new KernelConfig(1, WideGroup), _tables.View, argb.View, pw.View, costs.View, predJob.View, exact ? 1 : 0, S(208));
                        });
                        _prChoose(1, _tables.View, pw.View, predJob.View, image.View);
                    }
                    // rows a launch of the serial pass: by their pixels
                    int copyRows = Math.Max(1, S(512) / width);
                    void CopyRows() => Heavy(() =>
                    {
                        for (int k = 0; k <= height / copyRows + 1; k++)
                            _prCopy(1, argb.View, pw.View, image.View, predJob.View, exact ? 1 : 0, copyRows);
                    });
                    // the residual pass: one thread a pixel without source rewrites (low effort, or exact without
                    // near-lossless: the quantization is in the job, 1 = none); else serial over rows
                    if (lowEffort || exact)
                    {
                        var resid = Alloc(pix);
                        if (lowEffort || nearLossless == 100)
                        {
                            _prResiduals(pix, argb.View, resid.View, image.View, pw.View, predJob.View, lowEffort ? 1 : 0);
                            _gatedCopy(pix, resid.View, argb.View, slot.View, Vp8lStreamPlanGpu.SUsePredict, pix);
                        }
                        else
                        {
                            _prCopyStart(1, pw.View, predJob.View);
                            CopyRows();
                        }
                    }
                    else
                    {
                        _prCopyStart(1, pw.View, predJob.View);
                        CopyRows();
                    }
                    var bitsOut = Alloc(1);
                    _prBits(1, pw.View, bitsOut.View);
                    return bitsOut;
                });
                _putBitsGated(1, bw.Words.View, bw.State.View, predJob.View, 1, 1);
                _putBitsGated(1, bw.Words.View, bw.State.View, predJob.View, 0, 2);
                _putBitsFromGated(1, bw.Words.View, bw.State.View, predJob.View, bestBits.View, 0, -2, 3);
                var subJob = Alloc(Vp8lJob.Ints);
                _subsampleJob(1, predJob.View, bestBits.View, subJob.View);
                EncodeImageNoHuffman(bw, image, subJob, tileMax, quality, lowEffort);
            }
            // ApplyCrossColorFilter (its job is 0 x 0 when the slot does not use it)
            if (!lowEffort)
            {
                var image = AllocImage(crossTiles);
                var bestBits = Stage("cross color", () =>
                {
                    var st = Alloc(Vp8lCrossColorGpu.StateInts);
                    int tiles = Math.Max(1, LaunchScale / 2);
                    Heavy(() =>
                    {
                        for (int k = 0; k <= crossTiles / tiles + 1; k++)
                            _crossColor(new KernelConfig(1, WideGroup), _tables.View, argb.View, image.View, st.View, crossJob.View, quality, tiles);
                    });
                    var bitsOut = Alloc(1);
                    _optimizeSampling(1, image.View, crossJob.View, MaxTransformBits, bitsOut.View);
                    return bitsOut;
                });
                _putBitsGated(1, bw.Words.View, bw.State.View, crossJob.View, 1, 1);
                _putBitsGated(1, bw.Words.View, bw.State.View, crossJob.View, 1, 2);
                _putBitsFromGated(1, bw.Words.View, bw.State.View, crossJob.View, bestBits.View, 0, -2, 3);
                var subJob = Alloc(Vp8lJob.Ints);
                _subsampleJob(1, crossJob.View, bestBits.View, subJob.View);
                EncodeImageNoHuffman(bw, image, subJob, crossTiles, quality, lowEffort);
            }
            PutBits(bw, 0, 1);   // no more transforms
            var boxJob = Alloc(Vp8lJob.Ints);
            _gatedCopy(Vp8lJob.Ints, mainJob.View, boxJob.View, slot.View, Vp8lStreamPlanGpu.SBox, Vp8lJob.Ints);
            EncodeImageInternal(bw, argb, mainJob, cacheJob, boxJob, slot, pix, rawMax, quality, lowEffort, subConfigs);
            _bestDecideGated(1, bw.State.View, best.View, slot.View, Vp8lStreamPlanGpu.SActive, ~0);
            BwCopyDev(bw, bwBest, best, Vp8lGlueGpu.BestFlag);
            BwCopyDev(bwInit, bw, best, Vp8lGlueGpu.BestOn);   // VP8LBitWriterReset
        }
        BwCopyDev(bwBest, bw, best, Vp8lGlueGpu.BestOn);
    }
}

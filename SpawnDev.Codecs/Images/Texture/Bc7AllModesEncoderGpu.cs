// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BC7 with all eight modes on the accelerator, after bc7e (Binomial LLC, Apache 2.0; see NOTICE.md): the launches in bc7e's order. The kernels and how they work are in
// Bc7AllModesKernels. bc7e's order matters: of equally good blocks the first one stays.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using static SpawnDev.Codecs.Images.Texture.Bc7AllModesKernels;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The launches of BC7 blocks with <see cref="Bc7AllModesEncodeOptions"/> (used by <see cref="BcnEncoderGpu"/>).</summary>
internal sealed class Bc7AllModesEncoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _ti;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _tf;
    // Loaded on first use, each mode's when options need it: awaited by WarmUpAsync, else by the synchronous Encode.
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _start;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>?[] _lists = new Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>?[8];
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>?[] _modes = new Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>?[8];
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>? _pack;
    private readonly Dictionary<Bc7AllModesEncodeOptions, MemoryBuffer1D<int, Stride1D.Dense>> _settings = new();
    private readonly StageBuffer<int> _scratchA, _scratchB, _listOf1, _listOfOthers;
    /// <summary>For tests: blocks a launch.</summary>
    internal int? Wave;
    // Threads per block: 1 (it stores the whole result), or one for each int of it where a thread may store only its own element (WebGL).
    private readonly bool _scatters;
    private int Lanes => _scatters ? 1 : BlockInts;

    public Bc7AllModesEncoderGpu(Accelerator accelerator)
    {
        _accelerator = accelerator;
        _scatters = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true });
        var ti = new int[TableInts];
        var tf = new float[Bc7CellKernels.CellFloats];
        BuildTables(ti);
        Bc7CellKernels.PutCellFloats(tf);
        _ti = accelerator.Allocate1D<int>(ti.Length);
        _tf = accelerator.Allocate1D<float>(tf.Length);
        _ti.View.CopyFromCPU(ti);
        _tf.View.CopyFromCPU(tf);
        _scratchA = new(accelerator);
        _scratchB = new(accelerator);
        _listOf1 = new(accelerator);
        _listOfOthers = new(accelerator);
    }

    // ------------------------------------------------------------------
    // What the options need
    // ------------------------------------------------------------------

    private static bool Uses(Bc7AllModesEncodeOptions o, int mode)
    {
        var flag = (Bc7Modes)(1 << mode);
        return (o.OpaqueModes.HasFlag(flag) && !(o.Perceptual && mode is 4 or 5)) || o.AlphaModes.HasFlag(flag);
    }

    /// <summary>How many partitions a mode tries, from how many it chooses them, and whether that takes a list (else it tries them one after the other).</summary>
    private static (int Tries, int Partitions, bool Listed) TriesOf(Bc7AllModesEncodeOptions o, int mode)
    {
        int tries = mode switch { 0 => o.Tries.Mode0, 2 => o.Tries.Mode2, 7 => o.Tries.Mode7, _ => o.Tries.Modes1And3 };
        int partitions = mode switch { 0 => o.Partitions.Mode0, 2 => o.Partitions.Mode2, 7 => o.Partitions.Mode7, _ => o.Partitions.Modes1And3 };
        return tries >= partitions ? (partitions, partitions, false) : (tries, partitions, true);
    }

    /// <summary>The kernel that makes a mode's list (mode 3 has mode 1's), or -1.</summary>
    private static int ListOf(Bc7AllModesEncodeOptions o, int mode) => mode is 4 or 5 or 6 || !Uses(o, mode) || !TriesOf(o, mode).Listed ? -1 : (mode == 3 ? 1 : mode);

    private static Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int> ListKernelOf(int mode)
        => mode switch { 0 => List0Kernel, 1 => List1Kernel, 2 => List2Kernel, _ => List7Kernel };

    private static Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int> ModeKernelOf(int mode)
        => mode switch { 0 => Mode0Kernel, 1 => Mode1Kernel, 2 => Mode2Kernel, 3 => Mode3Kernel, 4 => Mode4Kernel, 5 => Mode5Kernel, 6 => Mode6Kernel, _ => Mode7Kernel };

    /// <summary>Compile and load the kernels these settings need, awaited (call before the synchronous <see cref="Encode"/> in a browser).</summary>
    public Task WarmUpAsync(Bc7AllModesEncodeOptions options)
    {
        var loads = new List<Func<Task>>();
        if (_start == null) loads.Add(async () => _start = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int>(StartKernel));
        for (int m = 0; m < 8; m++)
        {
            int mode = m, list = ListOf(options, m);
            if (list >= 0 && _lists[list] == null && (mode != 3 || ListOf(options, 1) < 0))
                loads.Add(async () => _lists[list] = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>(ListKernelOf(list)));
            if (Uses(options, mode) && _modes[mode] == null)
                loads.Add(async () => _modes[mode] = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>(ModeKernelOf(mode)));
        }
        if (_pack == null) loads.Add(async () => _pack = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(PackKernel));
        return loads.Count == 0 ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
    }

    private void Load(Bc7AllModesEncodeOptions options)
    {
        using var loads = KernelLoadBatch.Scope(_accelerator);
        _start ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int>(StartKernel);
        for (int mode = 0; mode < 8; mode++)
        {
            int list = ListOf(options, mode);
            if (list >= 0) _lists[list] ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>(ListKernelOf(list));
            if (Uses(options, mode))
                _modes[mode] ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<float>, int, int, int, int, int>(ModeKernelOf(mode));
        }
        _pack ??= _accelerator.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, int>(PackKernel);
    }

    /// <summary>The settings as the kernels read them. A buffer is never written again: launches that are still queued may read it.</summary>
    private ArrayView<int> SettingsOf(Bc7AllModesEncodeOptions o)
    {
        if (!_settings.TryGetValue(o, out var buffer))
        {
            var s = new int[SettingInts];
            s[SFlags] = (o.Perceptual ? Perceptual : 0) | (o.SearchLastBits ? SearchLastBits : 0);
            s[SUber] = o.UberLevel;
            s[SPasses] = o.LeastSquaresPasses;
            s[SVariations] = (int)o.Variations;
            var weights = new[] { o.Weights.First, o.Weights.Second, o.Weights.Third, o.Weights.Alpha };
            var factors = new[] { o.AlphaWeightFactors.First, o.AlphaWeightFactors.Second, o.AlphaWeightFactors.Third, o.AlphaWeightFactors.Alpha };
            for (int c = 0; c < 4; c++)
            {
                s[SWeights + c] = weights[c];
                s[SAlphaFactors + c] = weights[c] * factors[c];
            }
            _settings[o] = buffer = _accelerator.Allocate1D<int>(SettingInts);
            buffer.View.CopyFromCPU(s);
        }
        return buffer.View;
    }

    // ------------------------------------------------------------------
    // The launches
    // ------------------------------------------------------------------

    /// <summary>Blocks a launch takes: about as much work whatever the settings, so that none holds the GPU long.</summary>
    private int WaveOf(Bc7AllModesEncodeOptions options)
        => Wave ?? (1 << 17) >> (options.UberLevel switch { 0 => 0, 1 => 1, 4 => 3, _ => 2 } + (options.SearchLastBits ? 1 : 0));

    /// <summary>Queue the BC7 encode of rgba (width x height, edge pixels repeated) into blocks.</summary>
    public void Encode(ArrayView<byte> rgba, int width, int height, Bc7AllModesEncodeOptions options, ArrayView<byte> blocks)
    {
        Load(options);
        foreach (var _ in Launches(rgba, width, height, options, blocks)) { }
    }

    /// <summary><see cref="Encode"/> for a caller that can wait: never more than a few launches are under way.</summary>
    public async Task EncodeAsync(ArrayView<byte> rgba, int width, int height, Bc7AllModesEncodeOptions options, ArrayView<byte> blocks)
    {
        await WarmUpAsync(options);
        var pacer = new LaunchPacer(_accelerator);
        foreach (var _ in Launches(rgba, width, height, options, blocks)) await pacer.LaunchedAsync();
    }

    /// <summary>One launch of a mode's kernel, or (<see cref="List"/>) of the kernel that makes its list.</summary>
    private readonly record struct Step(int Mode, bool List, int What);

    /// <summary>What a wave takes, in bc7e's order: its search for blocks without alpha and the one for blocks with alpha.</summary>
    private static List<Step> StepsOf(Bc7AllModesEncodeOptions o)
    {
        var steps = new List<Step>();
        bool opaque(Bc7Modes mode) => o.OpaqueModes.HasFlag(mode);
        bool alpha(Bc7Modes mode) => o.AlphaModes.HasFlag(mode);
        void separate(int mode, Bc7Channels channels, int kinds)
        {
            for (int channel = 0; channel < 4; channel++)
                if (((int)channels >> channel & 1) != 0)
                    for (int fine = 0; fine < (mode == 4 ? 2 : 1); fine++)
                        if (mode == 5 || ((int)o.Mode4Indices >> fine & 1) != 0) steps.Add(new(mode, false, kinds | Full | channel | fine << 2));
        }
        void list(int mode)
        {
            if (TriesOf(o, mode).Listed) steps.Add(new(mode, true, 0));
        }
        void partitions(int mode, int kinds, bool lookFirst)
        {
            var (tries, _, listed) = TriesOf(o, mode);
            // from the third partition on they are tried without least squares and variations; then the best one is coded once more
            bool full = !lookFirst || tries <= 2;
            int what = kinds | (full ? Full : 0) | (listed ? Listed | (tries + 3) / 4 << ListShift : 0);
            for (int k = 0; k < tries; k++) steps.Add(new(mode, false, what | k));
            if (!full) steps.Add(new(mode, false, kinds | Again | Full));
        }

        if (opaque(Bc7Modes.Mode6)) steps.Add(new(6, false, OfOpaque | Full));
        if (opaque(Bc7Modes.Mode1) || opaque(Bc7Modes.Mode3)) list(1);
        if (opaque(Bc7Modes.Mode1)) partitions(1, OfOpaque, true);
        if (opaque(Bc7Modes.Mode0))
        {
            list(0);
            partitions(0, OfOpaque, false);
        }
        if (opaque(Bc7Modes.Mode3)) partitions(3, OfOpaque, true);
        if (opaque(Bc7Modes.Mode5) && !o.Perceptual) separate(5, o.Mode5Channels, OfOpaque);
        if (opaque(Bc7Modes.Mode2))
        {
            list(2);
            partitions(2, OfOpaque, false);
        }
        if (opaque(Bc7Modes.Mode4) && !o.Perceptual) separate(4, o.Mode4Channels, OfOpaque);

        if (alpha(Bc7Modes.Mode4)) separate(4, o.ChannelsWithAlpha(true), OfAlpha);
        if (alpha(Bc7Modes.Mode6)) steps.Add(new(6, false, OfAlpha | Full));
        if (alpha(Bc7Modes.Mode5)) separate(5, o.ChannelsWithAlpha(false), OfAlpha);
        if (alpha(Bc7Modes.Mode7))
        {
            list(7);
            partitions(7, OfAlpha, true);
        }
        return steps;
    }

    /// <summary>
    /// The launches one after the other: each step of the iterator has made one. A try reads the blocks' best from one scratch buffer and writes the new best to the other, so no launch
    /// reads what it writes. A block takes part in the launches for its kind; the others copy its best.
    /// </summary>
    private IEnumerable<int> Launches(ArrayView<byte> rgba, int width, int height, Bc7AllModesEncodeOptions options, ArrayView<byte> blocks)
    {
        int all = (width + 3) / 4 * ((height + 3) / 4), wave = WaveOf(options), most = Math.Min(all, wave), launches = 0;
        var settings = SettingsOf(options);
        var steps = StepsOf(options);
        int Ints(int mode) => (TriesOf(options, mode).Tries + 3) / 4;
        int others = 1, of1 = 1;
        foreach (var step in steps)
            if (step.List)
            {
                if (step.Mode == 1) of1 = Ints(1);
                else others = Math.Max(others, Ints(step.Mode));
            }
        var now = _scratchA.EnsureQueued((long)most * BlockInts);
        var next = _scratchB.EnsureQueued((long)most * BlockInts);
        // mode 3 reads mode 1's list after mode 0 has made its own
        var listOf1 = _listOf1.EnsureQueued((long)most * of1);
        var listOfOthers = _listOfOthers.EnsureQueued((long)most * others);
        for (int first = 0; first < all; first += wave)
        {
            int count = Math.Min(all - first, wave);
            _start!(count * Lanes, rgba, now, _ti.View, first, width, height, Lanes);
            yield return ++launches;
            foreach (var step in steps)
            {
                var list = step.Mode is 1 or 3 ? listOf1 : listOfOthers;
                if (step.List)
                {
                    var (tries, partitions, _) = TriesOf(options, step.Mode);
                    int lanes = _scatters ? 1 : Ints(step.Mode);
                    _lists[step.Mode]!(count * lanes, rgba, list, settings, _ti.View, partitions, tries, first, width, height, lanes);
                }
                else
                {
                    _modes[step.Mode]!(count * Lanes, rgba, now, next, list, settings, _ti.View, _tf.View, step.What, first, width, height, Lanes);
                    (now, next) = (next, now);
                }
                yield return ++launches;
            }
            _pack!(count * 4, now, blocks, _ti.View, first);
            yield return ++launches;
        }
    }

    public void Dispose()
    {
        _ti.Dispose();
        _tf.Dispose();
        _scratchA.Dispose();
        _scratchB.Dispose();
        _listOf1.Dispose();
        _listOfOthers.Dispose();
        foreach (var settings in _settings.Values) settings.Dispose();
    }
}

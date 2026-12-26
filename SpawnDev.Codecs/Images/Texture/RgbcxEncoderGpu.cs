// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// BC1 to BC5 blocks at the quality levels of rgbcx (bc7enc_rdo, Richard Geldreich, Jr., MIT or public domain; see NOTICE.md), bit for bit. RgbcxKernels has the steps; this class
// launches those that a level uses, for a wave of blocks at a time: a launch takes its blocks' state from one buffer and writes the new one to another, so that none reads what it
// writes. What each level does is rgbcx's table (encode_bc1(level, ...)).
//
// Beyond rgbcx: BC1 blocks with transparent pixels (the opaque ones alone are coded, with its way for black pixels), BC2, and signed one-channel blocks (its search, judged by what
// decoders make of signed ends).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Runtime.InteropServices;
using K = SpawnDev.Codecs.Images.Texture.RgbcxKernels;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>The launches behind <see cref="BcnEncodeOptions"/> (used by <see cref="BcnEncoderGpu"/>).</summary>
internal sealed class RgbcxEncoderGpu : IDisposable
{
    /// <summary>Blocks a launch takes: a million pixels, so that no launch holds the GPU long at the highest level.</summary>
    internal const int DefaultWave = 1 << 16;
    /// <summary>Orderings and pairs of a channel's ends that a launch tries for each block.</summary>
    private const int OrdersPerLaunch = 32, PairsPerLaunch = 2048;

    private readonly Accelerator _accelerator;
    private readonly int _lanes, _channelLanes, _wave;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables, _match;
    private readonly StageBuffer<int> _colourA, _colourB, _channelA, _channelB;
    private int _matchFor = -1;

    private Action<Index1D, ArrayView<int>, int>? _matchKernel;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>? _start, _axis;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>? _improve;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int>? _order;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>? _search;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int, int, int>? _channel;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int, int, int>? _pack;

    public RgbcxEncoderGpu(Accelerator accelerator, int wave = DefaultWave)
    {
        _accelerator = accelerator;
        _wave = wave;
        bool scatter = accelerator.Device.Satisfies(new AcceleratorRequirements { RequiresScatterStores = true });
        _lanes = scatter ? 1 : K.StateInts;
        _channelLanes = scatter ? 1 : K.ChannelInts;
        _tables = accelerator.Allocate1D<int>(K.TableInts);
        _tables.View.CopyFromCPU(Tables());
        _match = accelerator.Allocate1D<int>(1024);
        _colourA = new(accelerator);
        _colourB = new(accelerator);
        _channelA = new(accelerator);
        _channelB = new(accelerator);
    }

    /// <summary>rgbcx's tables, and those that follow from them.</summary>
    private static int[] Tables()
    {
        var t = new int[K.TableInts];
        using (var file = typeof(RgbcxEncoderGpu).Assembly.GetManifestResourceStream("SpawnDev.Codecs.RgbcxTables") ?? throw new InvalidOperationException("rgbcx's tables are missing from the assembly."))
            file.ReadExactly(MemoryMarshal.AsBytes(t.AsSpan(0, K.FileInts)));
        for (int way = 0; way < K.Ways4; way++)
        {
            int s = t[K.Starts4 + way], n0 = s & 31, n1 = (s >> 5 & 31) - n0, n2 = (s >> 10) - n0 - n1;
            if (Math.Max(Math.Max(n0, n1), Math.Max(n2, 16 - n0 - n1 - n2)) < 16) t[K.Number4 + n0 + (n1 << 4) + (n2 << 8)] = way;
        }
        for (int way = 0; way < K.Ways3; way++)
        {
            int s = t[K.Starts3 + way], n0 = s & 31, middle = (s >> 5) - n0, n1 = 16 - n0 - middle;
            if (Math.Max(Math.Max(n0, n1), middle) < 16) t[K.Number3 + n0 + (n1 << 4)] = way;
        }
        for (int i = 1; i < 577; i++) t[K.Inverse4 + i] = BitConverter.SingleToInt32Bits((float)((float)(3f / 255f) / (float)(9 * i)));
        for (int i = 1; i < 257; i++) t[K.Inverse3 + i] = BitConverter.SingleToInt32Bits((float)((float)(2f / 255f) / (float)(4 * i)));
        return t;
    }

    private static bool HasColour(BcnFormat f) => f is BcnFormat.Bc1 or BcnFormat.Bc1Alpha or BcnFormat.Bc2 or BcnFormat.Bc3;
    private static bool HasChannel(BcnFormat f) => f is BcnFormat.Bc3 or BcnFormat.Bc4 or BcnFormat.Bc4Signed or BcnFormat.Bc5 or BcnFormat.Bc5Signed;

    /// <summary>Compile and load the kernels for these formats at this level, awaited.</summary>
    public async Task WarmUpAsync(IEnumerable<BcnFormat> formats, BcnEncodeOptions options)
    {
        var a = _accelerator;
        bool colour = formats.Any(HasColour), channel = formats.Any(HasChannel), alpha = formats.Contains(BcnFormat.Bc1Alpha);
        var loads = new List<Func<Task>>();
        if (_matchKernel == null) loads.Add(async () => _matchKernel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, int>(K.MatchKernel));
        if (_pack == null) loads.Add(async () => _pack = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int, int, int>(K.PackKernel));
        if (channel && _channel == null)
            loads.Add(async () => _channel = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int, int, int>(K.ChannelKernel));
        if (colour)
        {
            var level = LevelOf(options.Level);
            if (NeedsBox(level) && _start == null) loads.Add(async () => _start = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.StartKernel));
            if (NeedsAxis(level, options, alpha) && _axis == null) loads.Add(async () => _axis = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.AxisKernel));
            if (_improve == null) loads.Add(async () => _improve = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.ImproveKernel));
            if (level.Orders4 > 0 && _order == null)
                loads.Add(async () => _order = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int>(K.OrderKernel));
            if (level.Rounds > 0 && _search == null)
                loads.Add(async () => _search = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>(K.SearchKernel));
        }
        if (loads.Count > 0) await KernelLoadBatch.TogetherAsync(a, loads.ToArray());
    }

    /// <summary>What <see cref="WarmUpAsync"/> does, on the calling thread.</summary>
    private void Load(BcnFormat format, BcnEncodeOptions options)
    {
        var a = _accelerator;
        using var loads = KernelLoadBatch.Scope(a);
        _matchKernel ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<int>, int>(K.MatchKernel);
        _pack ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int, int, int>(K.PackKernel);
        if (HasChannel(format)) _channel ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int, int, int>(K.ChannelKernel);
        if (!HasColour(format)) return;
        var level = LevelOf(options.Level);
        if (NeedsBox(level)) _start ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.StartKernel);
        if (NeedsAxis(level, options, format == BcnFormat.Bc1Alpha)) _axis ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.AxisKernel);
        _improve ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(K.ImproveKernel);
        if (level.Orders4 > 0) _order ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int, int>(K.OrderKernel);
        if (level.Rounds > 0) _search ??= a.LoadAutoGroupedStreamKernel<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int, int>(K.SearchKernel);
    }

    // ------------------------------------------------------------------ the levels

    /// <summary>What a level does: how pixels find their colours, where the ends start, how often they are improved, steps for the main axis (six), orderings of four and of three
    /// colours, rounds of the search, both starts, the orderings a second time.</summary>
    private readonly record struct LevelSteps(int Rule, int Start, int Passes, bool Six, int Orders4, int Orders3, int Rounds, bool Both, bool Twice);

    private static LevelSteps LevelOf(int level) => level switch
    {
        0 => new(K.Quiet, K.Box, 1, false, 0, 0, 0, false, false),
        1 => new(K.Quiet, K.Line, 1, false, 0, 0, 0, false, false),
        2 => new(K.Quiet, K.Axis, 1, false, 0, 0, 0, false, false),
        3 => new(K.Quiet, K.Axis, 2, false, 0, 0, 0, false, false),
        4 => new(K.Full, K.Axis, 2, true, 0, 0, 0, false, false),
        5 => new(K.Fast, K.Axis, 2, false, 0, 0, 0, false, false),
        6 => new(K.Fast, K.Axis, 2, false, 1, 1, 0, false, false),
        7 => new(K.Fast, K.Axis, 2, false, 4, 1, 0, false, false),
        8 => new(K.Fast, K.Axis, 2, false, 8, 1, 0, false, false),
        9 => new(K.Two, K.Axis, 2, false, 11, 3, 0, false, false),
        10 => new(K.Two, K.Axis, 2, false, 20, 8, 0, false, false),
        11 => new(K.Two, K.Axis, 2, false, 28, 16, 0, false, false),
        12 => new(K.Two, K.Axis, 2, false, 32, 32, 0, false, false),
        13 => new(K.Full, K.Axis, 2, true, 32, 32, 20, true, false),
        14 => new(K.Full, K.Axis, 2, true, 32, 32, 32, true, false),
        15 => new(K.Full, K.Axis, 2, true, 56, 32, 32, true, false),
        16 => new(K.Full, K.Axis, 2, true, 80, 32, 256, true, false),
        17 => new(K.Full, K.Axis, 2, true, 128, 32, 256, true, false),
        _ => new(K.Full, K.Axis, 2, true, 128, 32, 256, true, true),
    };

    private static bool NeedsBox(LevelSteps level) => level.Start != K.Axis || level.Both;
    private static bool NeedsAxis(LevelSteps level, BcnEncodeOptions options, bool alpha) => level.Start == K.Axis || alpha || options.TransparentBlack;

    // ------------------------------------------------------------------ the launches

    /// <summary>Queues all launches for a picture (the arguments are checked by the caller).</summary>
    public void Encode(ArrayView<byte> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, ArrayView<byte> blocks)
    {
        Load(format, options);
        foreach (var _ in Launches(rgba, width, height, format, options, blocks)) { }
    }

    /// <summary><see cref="Encode"/> for a caller that can wait: never more than a few launches are under way.</summary>
    public async Task EncodeAsync(ArrayView<byte> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, ArrayView<byte> blocks)
    {
        await WarmUpAsync(new[] { format }, options);
        var pacer = new LaunchPacer(_accelerator);
        foreach (var _ in Launches(rgba, width, height, format, options, blocks)) await pacer.LaunchedAsync();
    }

    /// <summary>The launches one after the other: each step of the iterator has made one.</summary>
    private IEnumerable<int> Launches(ArrayView<byte> rgba, int width, int height, BcnFormat format, BcnEncodeOptions options, ArrayView<byte> blocks)
    {
        int all = (width + 3) / 4 * ((height + 3) / 4), interpolation = (int)options.Interpolation, launches = 0;
        bool colour = HasColour(format), channel = HasChannel(format), bc1 = format is BcnFormat.Bc1 or BcnFormat.Bc1Alpha;
        bool signed = format is BcnFormat.Bc4Signed or BcnFormat.Bc5Signed;
        int parts = format is BcnFormat.Bc5 or BcnFormat.Bc5Signed ? 2 : 1, words = BcnDecoderGpu.BlockBytes(format) / 4;
        // three colours only from level 5 on
        bool three = bc1 && options.ThreeColors && options.Level >= 5, black = bc1 && options.TransparentBlack && options.Level >= 5;
        int layout = words << 4 | (signed ? 4 : 0) | (three || black ? 8 : 0) | (colour ? format == BcnFormat.Bc2 ? 2 : channel ? 1 : 0 : 3);
        int channels = format == BcnFormat.Bc3 ? 3 | 1 << 4 : 1 << 2 | parts << 4 | (signed ? 1 << 6 : 0);
        if (colour && _matchFor != interpolation)
        {
            _matchKernel!(1024, _match.View, interpolation);
            _matchFor = interpolation;
            yield return ++launches;
        }
        int most = Math.Min(all, _wave);
        var colourNow = _colourA.EnsureQueued(colour ? (long)most * K.StateInts : 1);
        var colourNext = _colourB.EnsureQueued(colour ? (long)most * K.StateInts : 1);
        var channelNow = _channelA.EnsureQueued(channel ? (long)most * parts * K.ChannelInts : 1);
        var channelNext = _channelB.EnsureQueued(channel ? (long)most * parts * K.ChannelInts : 1);
        for (int first = 0; first < all; first += _wave)
        {
            int count = Math.Min(all - first, _wave);
            if (channel)
            {
                int side = 2 * Math.Max(options.ChannelRadius, 0) + 1, rows = options.ChannelRadius < 0 ? 1 : 2 * side, step = options.ChannelRadius < 0 ? 1 : Math.Max(1, PairsPerLaunch / side);
                // the rows of a kind that is not wanted are left out, but for the first launch, which knows the blocks of one value
                int end = options.ChannelRadius >= 0 && options.ChannelModes == BcnChannelModes.EightValues ? side : rows;
                for (int from = 0; from < end; from += step)
                {
                    _channel!(count * parts * _channelLanes, rgba, channelNow, channelNext, channels, options.ChannelRadius, (int)options.ChannelModes, from, Math.Min(step, end - from), first, width, height, _channelLanes);
                    (channelNow, channelNext) = (channelNext, channelNow);
                    yield return ++launches;
                }
            }
            if (colour)
            {
                foreach (var launch in ColourLaunches(LevelOf(options.Level), three, black, format == BcnFormat.Bc1Alpha, interpolation))
                {
                    launch(count * _lanes, rgba, colourNow, colourNext, first, width, height);
                    (colourNow, colourNext) = (colourNext, colourNow);
                    yield return ++launches;
                }
            }
            _pack!(count * words, rgba, colourNow, channelNow, _match.View, blocks, layout, first, width, height);
            yield return ++launches;
        }
    }

    private delegate void ColourLaunch(int threads, ArrayView<byte> rgba, ArrayView<int> previous, ArrayView<int> next, int first, int width, int height);

    /// <summary>The launches for a wave's colours: rgbcx's encode_bc1 and encode_bc1_4color.</summary>
    private IEnumerable<ColourLaunch> ColourLaunches(LevelSteps level, bool three, bool black, bool alpha, int interpolation)
    {
        int leaveOut = alpha ? K.ClearPixels : black ? K.BlackPixels : K.NoPixels, six = level.Six ? 1 : 0;
        // level 5 compares no errors unless the choice between four and three colours needs them
        int rule = level.Rule == K.Fast && level.Orders4 == 0 && !three ? K.Quiet : level.Rule;
        yield return Start(level.Start == K.Axis ? _axis! : _start!, K.Job(rule, interpolation, leaveOut, level.Start, six, true));
        yield return Improve(K.Job(rule, interpolation, leaveOut, K.FirstStart, level.Passes, true));
        if (level.Both)
        {
            yield return Start(_start!, K.Job(rule, interpolation, leaveOut, K.BoxFloat));
            yield return Improve(K.Job(rule, interpolation, leaveOut, K.SecondStart, level.Passes, true));
        }
        for (int time = 0; time < (level.Twice ? 2 : 1); time++)
            foreach (var launch in Orders(rule, level.Orders4, time)) yield return launch;
        if (three)
        {
            yield return Improve(K.Job(K.ThreeColours, interpolation, leaveOut, K.ThreeColourStart, level.Passes, level.Orders3 == 0));
            foreach (var launch in Orders(K.ThreeColours, level.Orders3, 0)) yield return launch;
        }
        if (black || alpha)
        {
            // transparent pixels stay out of the opaque ones' choice; black ones may also take the block's own colours
            yield return Start(_axis!, K.Job(rule, interpolation, leaveOut, K.AxisOfSome));
            yield return Improve(K.Job(alpha ? K.ThreeColours : K.WithBlack, interpolation, leaveOut, K.SomePixels, level.Passes, true));
        }
        if (level.Rounds > 0)
            yield return (threads, rgba, previous, next, first, width, height) => _search!(threads, rgba, previous, next, _tables.View, K.Job(rule, interpolation, leaveOut), level.Rounds, first, width, height, _lanes);

        ColourLaunch Start(Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int> kernel, int job)
            => (threads, rgba, previous, next, first, width, height) => kernel(threads, rgba, previous, next, _tables.View, job, first, width, height, _lanes);

        ColourLaunch Improve(int job)
            => (threads, rgba, previous, next, first, width, height) => _improve!(threads, rgba, previous, next, _tables.View, _match.View, job, first, width, height, _lanes);

        IEnumerable<ColourLaunch> Orders(int how, int count, int time)
        {
            for (int from = 0; from < count; from += OrdersPerLaunch)
            {
                int start = from, tries = Math.Min(OrdersPerLaunch, count - from), job = K.Job(how, interpolation, leaveOut, time, 0, from + tries == count);
                yield return (threads, rgba, previous, next, first, width, height) => _order!(threads, rgba, previous, next, _tables.View, _match.View, job, start, tries, first, width, height, _lanes);
            }
        }
    }

    /// <summary>Release the tables and the blocks' states.</summary>
    public void Dispose()
    {
        _tables.Dispose();
        _match.Dispose();
        _colourA.Dispose();
        _colourB.Dispose();
        _channelA.Dispose();
        _channelB.Dispose();
    }
}

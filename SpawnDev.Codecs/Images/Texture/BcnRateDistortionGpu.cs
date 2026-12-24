// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The launches of the rate-distortion pass over finished BCn blocks (after bc7enc_rdo, Richard Geldreich, Jr., MIT or public domain; see NOTICE.md). What they do and why there may be
// more rounds than blocks in a part is in BcnRateDistortionKernels.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using K = SpawnDev.Codecs.Images.Texture.BcnRateDistortionKernels;

namespace SpawnDev.Codecs.Images.Texture;

/// <summary>
/// Makes encoded BC1 to BC5 and BC7 textures smaller for the general compressor that comes after them (Deflate, LZ4, GDeflate, Zstandard; in a file or on the way to the GPU). Blocks
/// take over runs of bytes from the blocks before them where that costs little quality. The result is still an ordinary texture of the same size in memory.
/// </summary>
/// <example>
/// <code>
/// using var encoder = new BcnEncoderGpu(accelerator);
/// using var reducer = new BcnRateDistortionGpu(accelerator);
/// await encoder.EncodeAsync(rgba, width, height, Bc7EncodeOptions.Linear, blocks);
/// await reducer.ReduceAsync(rgba, width, height, BcnFormat.Bc7, blocks, new BcnRateDistortionOptions { Lambda = 1 });
/// </code>
/// </example>
public sealed class BcnRateDistortionGpu : IDisposable
{
    /// <summary>Runs that a launch tries at most, unless a single part has more.</summary>
    private const long RunsPerLaunch = 1 << 22;
    /// <summary>Rounds between two looks at whether all parts are done, once they should be.</summary>
    private const int MoreRounds = 8;

    private readonly Accelerator _accelerator;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _table;
    private readonly StageBuffer<byte> _stageRgba, _stageBlocks;
    private readonly StageBuffer<int> _busyA, _busyB, _small, _scales, _words, _parts, _found, _left;
    // A settings buffer is never written again: launches that are still queued may read it.
    private readonly Dictionary<(BcnFormat, int, BcnRateDistortionOptions), MemoryBuffer1D<int, Stride1D.Dense>> _settings = new();

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int>? _flat;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>? _spread, _label;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int>? _smallAreas;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>? _scale;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>>? _load;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>>? _store;
    private Action<Index1D, ArrayView<int>>? _begin;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>? _count;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>? _searchBc7, _searchHalf;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>? _chooseBc7, _chooseHalf;

    /// <summary>For tests: runs a launch tries.</summary>
    internal long? Wave;
    /// <summary>For tests: rounds of the last picture beyond the blocks of a part.</summary>
    internal int ExtraRounds { get; private set; }

    /// <summary>The kernels are compiled on first use, or in <see cref="WarmUpAsync"/>.</summary>
    public BcnRateDistortionGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _table = accelerator.Allocate1D<int>(K.TableInts);
        _table.View.CopyFromCPU(K.Table());
        _stageRgba = new(accelerator);
        _stageBlocks = new(accelerator);
        _busyA = new(accelerator);
        _busyB = new(accelerator);
        _small = new(accelerator);
        _scales = new(accelerator);
        _words = new(accelerator);
        _parts = new(accelerator);
        _found = new(accelerator);
        _left = new(accelerator);
    }

    /// <summary>Compile and load the kernels for <paramref name="formats"/> (all when empty), awaited.</summary>
    public Task WarmUpAsync(params BcnFormat[] formats)
    {
        bool bc7 = formats.Length == 0 || formats.Contains(BcnFormat.Bc7), others = formats.Length == 0 || formats.Any(f => f != BcnFormat.Bc7);
        var loads = new List<Func<Task>>();
        if (_flat == null) loads.Add(async () => _flat = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int>(K.FlatKernel));
        if (_spread == null) loads.Add(async () => _spread = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(K.SpreadKernel));
        if (_label == null) loads.Add(async () => _label = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(K.LabelKernel));
        if (_smallAreas == null) loads.Add(async () => _smallAreas = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(K.SmallKernel));
        if (_scale == null) loads.Add(async () => _scale = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(K.ScaleKernel));
        if (_load == null) loads.Add(async () => _load = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>>(K.LoadKernel));
        if (_store == null) loads.Add(async () => _store = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>>(K.StoreKernel));
        if (_begin == null) loads.Add(async () => _begin = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(K.BeginKernel));
        if (_count == null) loads.Add(async () => _count = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(K.LeftKernel));
        if (bc7 && _searchBc7 == null) loads.Add(async () => _searchBc7 = await LoadSearchAsync(K.SearchBc7Kernel));
        if (bc7 && _chooseBc7 == null) loads.Add(async () => _chooseBc7 = await LoadChooseAsync(K.ChooseBc7Kernel));
        if (others && _searchHalf == null) loads.Add(async () => _searchHalf = await LoadSearchAsync(K.SearchHalfKernel));
        if (others && _chooseHalf == null) loads.Add(async () => _chooseHalf = await LoadChooseAsync(K.ChooseHalfKernel));
        return loads.Count == 0 ? Task.CompletedTask : KernelLoadBatch.TogetherAsync(_accelerator, loads.ToArray());
    }

    private Task<Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>> LoadSearchAsync(
        Action<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int> kernel)
        => _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int, int>(kernel);

    private Task<Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>> LoadChooseAsync(
        Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int> kernel)
        => _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int, int>(kernel);

    // ------------------------------------------------------------------
    // Settings
    // ------------------------------------------------------------------

    /// <summary>What a pass over a picture's blocks works on: whole blocks, or eight bytes of each (<paramref name="Word"/>: the first of its words).</summary>
    private readonly record struct Pass(int Kind, int Word, int Channel);

    private static Pass[] PassesOf(BcnFormat format) => format switch
    {
        BcnFormat.Bc7 => new Pass[] { new(K.Bc7, 0, 0) },
        BcnFormat.Bc1 or BcnFormat.Bc1Alpha => new Pass[] { new(K.Color, 0, 0) },
        BcnFormat.Bc2 => new Pass[] { new(K.Alpha4, 0, 3), new(K.Color, 2, 0) },
        BcnFormat.Bc3 => new Pass[] { new(K.Channel, 0, 3), new(K.Color, 2, 0) },
        BcnFormat.Bc4 or BcnFormat.Bc4Signed => new Pass[] { new(K.Channel, 0, 0) },
        _ => new Pass[] { new(K.Channel, 0, 0), new(K.Channel, 2, 1) },
    };

    private static bool LooksForFlatAreas(Pass pass, BcnRateDistortionOptions o) => o.ProtectFlatAreas && pass.Kind is K.Bc7 or K.Color;

    /// <summary>How many blocks before it a block looks at.</summary>
    private static int PreviousOf(BcnFormat format, BcnRateDistortionOptions o) => Math.Max(1, o.LookBackBytes / BcnDecoderGpu.BlockBytes(format));

    private ArrayView<int> SettingsOf(BcnFormat format, int number, Pass pass, BcnRateDistortionOptions o)
    {
        if (!_settings.TryGetValue((format, number, o), out var buffer))
        {
            bool color = pass.Kind == K.Color, bc7 = pass.Kind == K.Bc7, bc1 = format is BcnFormat.Bc1 or BcnFormat.Bc1Alpha;
            var weights = bc7 ? o.Weights : (color ? (o.Weights.Red, o.Weights.Green, o.Weights.Blue, 0) : (1, 0, 0, 0));
            var s = new int[K.SettingInts];
            s[K.SKind] = pass.Kind;
            s[K.SBytes] = bc7 ? 16 : 8;
            s[K.SStride] = BcnDecoderGpu.BlockBytes(format);
            s[K.SWord] = pass.Word;
            s[K.SPrevious] = PreviousOf(format, o);
            s[K.SFlags] = (o.TwoRuns ? K.Two : 0) | (o.MovedRuns ? K.Moved : 0) | (o.KeepExactBlocks ? K.KeepExact : 0) | (bc1 && (o.ThreeColors || format == BcnFormat.Bc1Alpha) ? K.ThreeColors : 0)
                | (bc1 && (o.TransparentBlack || format == BcnFormat.Bc1Alpha) ? K.Black : 0) | (color && !bc1 ? K.FourColors : 0) | (format == BcnFormat.Bc1Alpha ? K.HasAlpha : 0)
                | (format is BcnFormat.Bc4Signed or BcnFormat.Bc5Signed ? K.Signed : 0);
            s[K.SInterpolation] = (int)o.Interpolation;
            s[K.SChannel] = pass.Channel;
            (s[K.SWeights], s[K.SWeights + 1], s[K.SWeights + 2], s[K.SWeights + 3]) = weights;
            // bc7enc_rdo's arithmetic: every step a float
            void put(int at, float value) => s[at] = BitConverter.SingleToInt32Bits(value);
            float part = 1.0f / (weights.Item1 + weights.Item2 + weights.Item3 + weights.Item4), lambda = o.Lambda;
            float smooth = o.SmoothBlockScale ?? (color ? Lerp(15, 50, Math.Min(1, lambda / 8)) : (bc7 ? Lerp(15, 50, Math.Min(1, lambda / 4)) : Lerp(10, 30, Math.Min(1, lambda / 4))));
            put(K.SLambda, lambda);
            put(K.SErrorScale, part / 16);
            put(K.SMostRise, o.MostErrorGrowth * o.MostErrorGrowth);
            put(K.SSmooth, smooth);
            put(K.SFromSmooth, 1.0f - smooth);
            put(K.SDeviation, o.SmoothBlockDeviation);
            put(K.SFlat, LooksForFlatAreas(pass, o) ? Math.Max(smooth, 120 * Math.Min(lambda, 3)) : 0);
            _settings[(format, number, o)] = buffer = _accelerator.Allocate1D<int>(K.SettingInts);
            buffer.View.CopyFromCPU(s);
        }
        return buffer.View;
    }

    private static float Lerp(float a, float b, float s) => a + (float)((b - a) * s);

    // ------------------------------------------------------------------
    // The launches
    // ------------------------------------------------------------------

    /// <summary>
    /// Make a picture's blocks smaller for a general compressor, in place. The last launches may still be under way when the task completes.
    /// </summary>
    /// <param name="rgba">The picture the blocks were made from: <paramref name="width"/> x <paramref name="height"/> pixels of 4 bytes (signed ones for the signed formats).</param>
    /// <param name="width">Its width in pixels.</param>
    /// <param name="height">Its height in pixels.</param>
    /// <param name="format">The blocks' format: any but BC6H.</param>
    /// <param name="blocks">The blocks of any encoder, row by row (<see cref="BcnDecoderGpu.BlocksSize"/> bytes).</param>
    /// <param name="options">How far to go.</param>
    public async Task ReduceAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height, BcnFormat format, ArrayView1D<byte, Stride1D.Dense> blocks, BcnRateDistortionOptions options)
    {
        Validate(rgba.Length, width, height, format, blocks.Length, options);
        await WarmUpAsync(format);
        var pacer = new LaunchPacer(_accelerator);
        int across = (width + 3) / 4, down = (height + 3) / 4, all = across * down, words = BcnDecoderGpu.BlockBytes(format) / 4 * all;
        var passes = PassesOf(format);
        var busy = _busyA.EnsureQueued(all);
        var next = _busyB.EnsureQueued(all);
        var small = _small.EnsureQueued(all);
        var scales = _scales.EnsureQueued(all);
        var data = _words.EnsureQueued(words);
        if (passes.Any(p => LooksForFlatAreas(p, options)))
        {
            _flat!(all, rgba, busy, width, height);
            await pacer.LaunchedAsync();
            for (int pass = 0; pass < 33; pass++)
            {
                _spread!(all, busy, next, across, down, pass == 0 ? 1 : 5);
                (busy, next) = (next, busy);
                await pacer.LaunchedAsync();
            }
            for (int step = 0; step <= K.LabelSteps; step++)
            {
                _label!(all, busy, next, across, down, step == 0 ? 1 : 0);
                (busy, next) = (next, busy);
                await pacer.LaunchedAsync();
            }
            _smallAreas!(all, busy, small, across, down);
            await pacer.LaunchedAsync();
        }
        _load!(words, blocks, data);
        await pacer.LaunchedAsync();

        int partBlocks = Math.Min(options.BlocksPerPart, all), parts = (all + partBlocks - 1) / partBlocks, previous = PreviousOf(format, options);
        var state = _parts.EnsureQueued((long)parts * K.PartInts);
        // runs a thread tries: every length from the shortest on at each place, moved ones also at each other place
        int kinds = (format == BcnFormat.Bc7 ? 16 : 8) - K.ShortestRun + 1, each = options.MovedRuns ? kinds * (kinds + 1) * (2 * kinds + 1) / 6 : kinds * (kinds + 1) / 2;
        int wave = (int)Math.Clamp((Wave ?? RunsPerLaunch) / ((long)previous * each), 1, parts);
        var found = _found.EnsureQueued((long)wave * previous * K.FoundInts);
        var left = _left.EnsureQueued(1);
        var search = format == BcnFormat.Bc7 ? _searchBc7! : _searchHalf!;
        var choose = format == BcnFormat.Bc7 ? _chooseBc7! : _chooseHalf!;
        ExtraRounds = 0;
        for (int p = 0; p < passes.Length; p++)
        {
            var settings = SettingsOf(format, p, passes[p], options);
            _scale!(all, rgba, busy, small, scales, settings, width, height);
            await pacer.LaunchedAsync();
            _begin!(parts * K.PartInts, state);
            await pacer.LaunchedAsync();
            for (int rounds = partBlocks; ; rounds = MoreRounds)
            {
                for (int round = 0; round < rounds; round++)
                    for (int first = 0; first < parts; first += wave)
                    {
                        int count = Math.Min(wave, parts - first);
                        for (int second = 0; second < (options.TwoRuns ? 2 : 1); second++)
                        {
                            search(count * previous, data, rgba, scales, state, found, settings, _table.View, first, partBlocks, second, width, height);
                            await pacer.LaunchedAsync();
                            choose(count, data, state, found, settings, first, partBlocks, all, second);
                            await pacer.LaunchedAsync();
                        }
                    }
                _count!(1, state, left, parts, partBlocks, all);
                if ((await left.SubView(0, 1).CopyToHostAsync())[0] == 0) break;
                ExtraRounds += MoreRounds;
            }
        }
        _store!(words, data, blocks);
        await pacer.LaunchedAsync();
    }

    /// <summary>Make a picture's blocks held by the host smaller for a general compressor; returns the new blocks.</summary>
    public async Task<byte[]> ReduceAsync(ReadOnlyMemory<byte> rgba, int width, int height, BcnFormat format, ReadOnlyMemory<byte> blocks, BcnRateDistortionOptions options)
    {
        Validate(rgba.Length, width, height, format, blocks.Length, options);
        long n = 4L * width * height, size = BcnDecoderGpu.BlocksSize(format, width, height);
        _stageRgba.Ensure(n);
        _stageBlocks.Ensure(size);
        DeviceTransfer.Upload(_stageRgba.View, rgba.Span.Slice(0, (int)n));
        DeviceTransfer.Upload(_stageBlocks.View, blocks.Span.Slice(0, (int)size));
        await ReduceAsync(_stageRgba.View, width, height, format, _stageBlocks.View, options);
        return await DeviceTransfer.DownloadAsync(_stageBlocks.View, size);
    }

    /// <summary>Make a picture's blocks held in browser TypedArrays smaller for a general compressor; returns the new blocks.</summary>
    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    public async Task<Uint8Array> ReduceAsync(TypedArray rgba, int width, int height, BcnFormat format, TypedArray blocks, BcnRateDistortionOptions options)
    {
        Validate(rgba.ByteLength, width, height, format, blocks.ByteLength, options);
        long size = BcnDecoderGpu.BlocksSize(format, width, height);
        _stageRgba.Ensure(rgba.ByteLength);
        _stageBlocks.Ensure(blocks.ByteLength);
        DeviceTransfer.Upload(_stageRgba.View, rgba);
        DeviceTransfer.Upload(_stageBlocks.View, blocks);
        await ReduceAsync(_stageRgba.View, width, height, format, _stageBlocks.View, options);
        return await DeviceTransfer.DownloadUint8ArrayAsync(_stageBlocks.View, size);
    }

    private static void Validate(long rgba, int width, int height, BcnFormat format, long blocks, BcnRateDistortionOptions options)
    {
        ArgumentNullException.ThrowIfNull(options);
        options.Validate(format);
        if (width < 1 || height < 1) throw new ArgumentOutOfRangeException(nameof(width));
        if (4L * width * height > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "The picture is too large.");
        if (rgba < 4L * width * height) throw new ArgumentException("rgba too short.", nameof(rgba));
        if (blocks < BcnDecoderGpu.BlocksSize(format, width, height)) throw new ArgumentException("blocks too short.", nameof(blocks));
    }

    /// <summary>Release the kernels' buffers.</summary>
    public void Dispose()
    {
        _table.Dispose();
        _stageRgba.Dispose();
        _stageBlocks.Dispose();
        foreach (var buffer in new[] { _busyA, _busyB, _small, _scales, _words, _parts, _found, _left }) buffer.Dispose();
        foreach (var buffer in _settings.Values) buffer.Dispose();
    }
}

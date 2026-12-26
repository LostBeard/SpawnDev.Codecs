// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (libaom: BSD-2-Clause +
// AV1 Patent License 1.0).
//
// Takes the noise out of a film's pictures before they are coded, and finds the film grain that looks like it (libaom's aom_denoise_and_model_run). Host side: launches of Av1DenoiseKernels, and
// Av1NoiseModel, which solves the equations.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

/// <summary>A film's denoiser and what is known of its noise. For the pictures of one size and format.</summary>
internal sealed class Av1GrainEstimatorGpu : IDisposable
{
    /// <summary>A picture's autoregression is told from at most so many of its flat blocks, spread over it: half a million samples. Its strength is told from all.</summary>
    internal const int MostObserved = 512;
    /// <summary>Floats that a launch works on at most, more only for a single row of blocks.</summary>
    internal int MostWork = 1 << 24;

    private readonly Accelerator _acc;
    private readonly int _width, _height, _chromaWidth, _chromaHeight, _ssX, _ssY, _bitDepth, _planes, _blocksX, _blocks;
    private readonly bool _fullRange;
    private readonly Av1NoiseParams _noiseParams;
    private MemoryBuffer1D<int, Stride1D.Dense>? _samples, _noise, _fits, _features, _measures, _list, _products, _sums;
    private MemoryBuffer1D<float, Stride1D.Dense>? _tables, _work, _planesOut;

    private Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int>? _take;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> _put = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _compare = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1DenoiseParams> _fit = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>, Av1DenoiseParams> _across = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, Av1DenoiseParams> _down = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, Av1DenoiseParams> _back = null!;
    private Action<Index1D, ArrayView<float>, ArrayView<float>, Av1DenoiseParams, int> _gather = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, Av1DenoiseParams> _finish = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1NoiseParams> _flat = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1NoiseParams> _measure = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1NoiseParams> _observe = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _sum = null!;

    private readonly HashSet<long> _seen = new();
    private int _renewAt = 1;

    /// <summary>What is known of the noise.</summary>
    internal Av1NoiseModel Model { get; }

    /// <summary>The blocks of the last picture that were found flat (diagnostics).</summary>
    internal bool[] LastFlat { get; private set; } = Array.Empty<bool>();

    /// <summary>
    /// The film grain for the pictures from here on; null: none yet, their noise stays in them. It is described anew where the noise becomes another, and where it is known from twice as many pictures:
    /// a new description takes about 140 bytes, the same one again takes 3.
    /// </summary>
    internal Av1FilmGrainParams? Grain { get; private set; }

    internal Av1GrainEstimatorGpu(Accelerator accelerator, int width, int height, ChromaSampling chroma, int bitDepth, bool monochrome, bool fullRange, bool asLibaom = false)
    {
        (_acc, _width, _height, _bitDepth, _fullRange, _planes) = (accelerator, width, height, bitDepth, fullRange, monochrome ? 1 : 3);
        (_ssX, _ssY) = (chroma.SubsamplingX(), chroma.SubsamplingY());
        (_chromaWidth, _chromaHeight) = ((width + _ssX) >> _ssX, (height + _ssY) >> _ssY);
        const int size = Av1NoiseModel.BlockSize;
        _blocksX = (width + size - 1) / size;
        _blocks = _blocksX * ((height + size - 1) / size);
        Model = new(_planes, bitDepth, 1 << (_ssX + _ssY)) { AsLibaom = asLibaom };
        _noiseParams = new()
        {
            Width = width, Height = height, ChromaWidth = width >> _ssX, ChromaHeight = height >> _ssY, SsX = _ssX, SsY = _ssY,
            ChromaStride = _chromaWidth, CbAt = PlaneAt(1), CrAt = PlaneAt(2), BlocksX = _blocksX, Blocks = _blocks,
        };
    }

    private int PlaneAt(int plane) => plane == 0 ? 0 : _width * _height + (plane - 1) * _chromaWidth * _chromaHeight;
    private (int Width, int Height) SizeOf(int plane) => plane == 0 ? (_width, _height) : (_chromaWidth, _chromaHeight);

    private async Task EnsureAsync()
    {
        if (_take != null) return;
        Action<Index1D, ArrayView<byte>, ArrayView<int>, int, int> take = null!;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => take = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, int, int>(Av1DenoiseKernels.TakeKernel),
            async () => _put = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(Av1DenoiseKernels.PutKernel),
            async () => _compare = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(Av1DenoiseKernels.CompareKernel),
            async () => _fit = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1DenoiseParams>(Av1DenoiseKernels.FitKernel),
            async () => _across = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<float>, ArrayView<float>, Av1DenoiseParams>(Av1DenoiseKernels.AcrossKernel),
            async () => _down = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, Av1DenoiseParams>(Av1DenoiseKernels.DownKernel),
            async () => _back = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, Av1DenoiseParams>(Av1DenoiseKernels.BackKernel),
            async () => _gather = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<float>, Av1DenoiseParams, int>(Av1DenoiseKernels.GatherKernel),
            async () => _finish = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, Av1DenoiseParams>(Av1DenoiseKernels.FinishKernel),
            async () => _flat = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1NoiseParams>(Av1DenoiseKernels.FlatKernel),
            async () => _measure = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1NoiseParams>(Av1DenoiseKernels.MeasureKernel),
            async () => _observe = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1NoiseParams>(Av1DenoiseKernels.ObserveKernel),
            async () => _sum = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(Av1DenoiseKernels.SumKernel));
        long samples = PlaneAt(_planes);
        _samples = _acc.Allocate1D<int>(samples);
        _noise = _acc.Allocate1D<int>(samples);
        _features = _acc.Allocate1D<int>((long)_blocks * Av1NoiseModel.Features);
        _measures = _acc.Allocate1D<int>((long)_blocks * _planes * Av1DenoiseKernels.MeasureInts);
        int observed = Math.Min(_blocks, MostObserved);
        _list = _acc.Allocate1D<int>(observed);
        _products = _acc.Allocate1D<int>(2L * observed * Av1NoiseModel.Products);
        _sums = _acc.Allocate1D<int>(2L * _planes * Av1NoiseModel.Products);
        _take = take;
    }

    // ------------------------------------------------------------------
    // A film's picture
    // ------------------------------------------------------------------

    /// <summary>
    /// The picture in the planes without its noise (the planes are changed), once it is known what the noise is: until then it stays as it is. <paramref name="picture"/> is its number; the same one
    /// can come again, and its noise is measured only once. <paramref name="level"/>: <see cref="TakeNoiseAsync"/>.
    /// </summary>
    internal async Task CleanAsync(long picture, ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v, int level)
    {
        await TakeNoiseAsync(y, u, v, level);
        if (_seen.Add(picture))
        {
            var found = await MeasureAsync();
            if (found == Av1NoiseModel.Finding.Another) _renewAt = 1;
            if (Model.Pictures >= _renewAt && found != Av1NoiseModel.Finding.Nothing)
            {
                Grain = Model.Grain(_fullRange);
                _renewAt = 2 * Model.Pictures;
            }
        }
        if (Grain == null) return;
        for (int plane = 0; plane < _planes; plane++)
        {
            var view = plane == 0 ? y : plane == 1 ? u : v;
            var (width, height) = SizeOf(plane);
            int wide = _bitDepth > 8 ? 1 : 0;
            _put(new Index1D(width * height << wide), _samples!.View, _noise!.View, view, PlaneAt(plane), wide);
        }
        await _acc.SynchronizeAsync();
    }

    /// <summary><see cref="Grain"/> for picture <paramref name="picture"/>, with a seed of its own.</summary>
    internal Av1FilmGrainParams? GrainOf(long picture)
    {
        if (Grain == null) return null;
        var grain = Grain.Clone();
        grain.GrainSeed = Av1FilmGrainTable.Seed(grain.GrainSeed, picture);
        return grain;
    }

    /// <summary>Refuses what an encoder's options cannot have together.</summary>
    internal static void Check(int? level, string name, bool otherGrain, bool lossless)
    {
        if (level == null) return;
        if (level is < 1 or > 50) throw new ArgumentOutOfRangeException(name, level, "A noise level is 1 to 50.");
        if (lossless) throw new ArgumentException($"Lossless pictures keep their noise: no {name} with them.");
        if (otherGrain) throw new ArgumentException($"{name} finds the film grain by itself: no other grain with it.");
    }

    /// <summary>A picture more of a film whose noise was taken out by somebody else: the picture, and the same without noise.</summary>
    internal async Task<Av1NoiseModel.Finding> CompareAsync(ArrayView1D<byte, Stride1D.Dense>[] noisy, ArrayView1D<byte, Stride1D.Dense>[] clean)
    {
        await EnsureAsync();
        int wide = _bitDepth > 8 ? 1 : 0;
        for (int plane = 0; plane < _planes; plane++)
        {
            var (width, height) = SizeOf(plane);
            _take!(new Index1D(width * height), noisy[plane], _samples!.View, PlaneAt(plane), wide);
            _compare(new Index1D(width * height), clean[plane], _samples.View, _noise!.View, PlaneAt(plane), wide);
        }
        return await MeasureAsync();
    }

    // ------------------------------------------------------------------
    // The denoiser
    // ------------------------------------------------------------------

    /// <summary>
    /// Finds the noise of a picture's samples (aom_wiener_denoise_2d). <paramref name="level"/> is ten times libaom's noise level, as aomenc's <c>--denoise-noise-level</c> counts: what is taken out is
    /// noise with a deviation of <paramref name="level"/> / 5.5 8-bit samples.
    /// </summary>
    internal async Task TakeNoiseAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v, int level)
    {
        await EnsureAsync();
        var pacer = new LaunchPacer(_acc);
        _tables ??= _acc.Allocate1D(Av1DenoiseKernels.Tables());
        _planesOut ??= _acc.Allocate1D<float>(PlaneAt(_planes));
        int wide = _bitDepth > 8 ? 1 : 0;
        for (int plane = 0; plane < _planes; plane++)
        {
            var (width, height) = SizeOf(plane);
            _take!(new Index1D(width * height), plane == 0 ? y : plane == 1 ? u : v, _samples!.View, PlaneAt(plane), wide);
            int logW = plane == 0 ? 5 : 5 - _ssX, logH = plane == 0 ? 5 : 5 - _ssY, rows = (height + (1 << logH) - 1) >> logH;
            double most = (1 << _bitDepth) - 1, strength = level / 10.0;
            var p = new Av1DenoiseParams
            {
                Width = width, Height = height, Offset = PlaneAt(plane), LogW = logW, LogH = logH, Pairs = ((width + (1 << logW) - 1) >> logW) + 1, Most = (1 << _bitDepth) - 1,
                Noise = (float)(strength * strength / 10000 * (1 << (logW + logH)) / 8 * most * most), Share = 1f / (1 << (logW + logH)),
                Drop = _bitDepth - 8, SlopeX = (float)((1 << (_bitDepth - 8)) / Spread(1 << logW, 1 << logH)), SlopeY = (float)((1 << (_bitDepth - 8)) / Spread(1 << logH, 1 << logW)),
            };
            long rowFloats = 2L * p.Pairs << (logW + logH);
            int atOnce = (int)Math.Clamp(MostWork / rowFloats, 1, rows + 1);
            if (plane == 0)
            {
                // (enough for chroma: its blocks are as many and no larger)
                _work ??= _acc.Allocate1D<float>(rowFloats * atOnce);
                _fits ??= _acc.Allocate1D<int>(_work.Length / (1 << (10 - _ssX - _ssY)) * Av1DenoiseKernels.FitInts);
            }
            atOnce = (int)Math.Clamp(_work!.Length / rowFloats, 1, rows + 1);
            for (int layers = 0; layers < 2; layers++)
            {
                p.First = layers == 0 ? 1 : 0;
                p.Shift = layers == 0 ? 0 : (1 << logH) >> 1;
                int all = rows + layers;
                for (int first = 0; first < all; first += atOnce)
                {
                    int count = Math.Min(atOnce, all - first), pairs = count * p.Pairs;
                    p.FirstRow = first;
                    int top = Math.Max(0, (first << logH) - p.Shift), bottom = Math.Min(height, ((first + count) << logH) - p.Shift);
                    if (bottom <= top) continue;
                    _fit(new Index1D(2 * pairs), _samples.View, _fits!.View, p);
                    await pacer.LaunchedAsync();
                    _across(new Index1D(pairs << logH), _samples.View, _fits.View, _tables.View, _work.View, p);
                    await pacer.LaunchedAsync();
                    _down(new Index1D(pairs * (((1 << logW) >> 1) + 1)), _tables.View, _work.View, p);
                    await pacer.LaunchedAsync();
                    _back(new Index1D(pairs << logH), _fits.View, _tables.View, _work.View, p);
                    await pacer.LaunchedAsync();
                    _gather(new Index1D((bottom - top) * width), _work.View, _planesOut.View, p, top);
                    await pacer.LaunchedAsync();
                }
            }
            _finish(new Index1D(width * height), _samples.View, _planesOut.View, _noise!.View, p);
            await pacer.LaunchedAsync();
        }
        await _acc.SynchronizeAsync();

        // the squared distances from the middle of a row of n samples, in half samples, over a block with so many rows
        static double Spread(int n, int rows) => rows * (n * ((double)n * n - 1) / 3);
    }

    /// <summary>The picture of <see cref="TakeNoiseAsync"/> without its noise, on the host (tests).</summary>
    internal async Task<int[]> CleanSamplesAsync()
    {
        int[] samples = await _samples!.CopyToHostAsync(), noise = await _noise!.CopyToHostAsync();
        for (int i = 0; i < samples.Length; i++) samples[i] -= noise[i];
        return samples;
    }

    // ------------------------------------------------------------------
    // The model
    // ------------------------------------------------------------------

    /// <summary>Measures the noise that was found and adds it to the model (aom_noise_model_update).</summary>
    private async Task<Av1NoiseModel.Finding> MeasureAsync()
    {
        var p = _noiseParams;
        _flat(new Index1D(_blocks), _samples!.View, _features!.View, p);
        _measure(new Index1D(_blocks * _planes), _samples.View, _noise!.View, _measures!.View, p);
        int[] features = await _features.CopyToHostAsync(), measures = await _measures.CopyToHostAsync();
        bool[] flat = LastFlat = Av1NoiseModel.FlatBlocks(features, _bitDepth);
        var where = new List<int>();
        var blocks = new List<Av1NoiseModel.BlockNoise>();
        for (int b = 0; b < _blocks; b++)
        {
            if (!flat[b]) continue;
            where.Add(b);
            blocks.Add(new(measures[b * Av1DenoiseKernels.MeasureInts] / (double)Samples(0, b), Variance(0, b), _planes == 1 ? -1 : Variance(1, b), _planes == 1 ? -1 : Variance(2, b)));
        }
        if (where.Count <= 1) return Av1NoiseModel.Finding.Nothing;

        // the autoregression: from all flat blocks, or every so-and-so-many-th
        int count = Math.Min(where.Count, MostObserved);
        var list = new int[_list!.Length];
        var observations = new long[_planes];
        for (int f = 0; f < count; f++)
        {
            int b = where[(int)((long)f * where.Count / count)], x = b % _blocksX, y = b / _blocksX;
            bool left = x > 0 && flat[b - 1], right = x + 1 < _blocksX && flat[b + 1], above = y > 0 && flat[b - _blocksX];
            list[f] = b | (left ? Av1DenoiseKernels.LeftToo : 0) | (right ? Av1DenoiseKernels.RightToo : 0) | (above ? Av1DenoiseKernels.AboveToo : 0);
            for (int plane = 0; plane < _planes; plane++)
            {
                const int size = Av1NoiseModel.BlockSize, lag = Av1NoiseModel.Lag;
                int bw = plane == 0 ? size : size >> _ssX, bh = plane == 0 ? size : size >> _ssY, w = plane == 0 ? p.Width : p.ChromaWidth, h = plane == 0 ? p.Height : p.ChromaHeight;
                int across = Math.Min(w - x * bw - lag, right ? bw : bw - lag) - (left ? 0 : lag), down = Math.Min(h - y * bh, bh) - (above ? 0 : lag);
                if (across > 0 && down > 0) observations[plane] += (long)across * down;
            }
        }
        _list.View.CopyFromCPU(list);
        var pacer = new LaunchPacer(_acc);
        for (int plane = 0; plane < _planes; plane++)
        {
            p.Plane = plane;
            _observe(new Index1D(count * Av1NoiseModel.Entries), _noise.View, _list.View, _products!.View, p);
            await pacer.LaunchedAsync();
            _sum(new Index1D(Av1NoiseModel.Products), _products.View, _sums!.View, plane, count);
            await pacer.LaunchedAsync();
        }
        int[] sums = await _sums!.CopyToHostAsync();
        var products = new double[_planes][];
        for (int plane = 0; plane < _planes; plane++)
        {
            products[plane] = new double[Av1NoiseModel.Products];
            for (int k = 0; k < Av1NoiseModel.Products; k++)
            {
                int at = 2 * (plane * Av1NoiseModel.Products + k);
                products[plane][k] = Av1NoiseModel.Wide(sums[at], sums[at + 1]);
            }
        }
        return Model.Add(products, observations, blocks);

        int Samples(int plane, int b)
        {
            const int size = Av1NoiseModel.BlockSize;
            int bw = plane == 0 ? size : size >> _ssX, bh = plane == 0 ? size : size >> _ssY;
            int across = Math.Min((plane == 0 ? p.Width : p.ChromaWidth) - b % _blocksX * bw, bw), down = Math.Min((plane == 0 ? p.Height : p.ChromaHeight) - b / _blocksX * bh, bh);
            return Math.Max(0, across) * Math.Max(0, down);
        }
        double Variance(int plane, int b)
        {
            int n = Samples(plane, b), at = (plane * _blocks + b) * Av1DenoiseKernels.MeasureInts;
            if (n <= Av1NoiseModel.BlockSize) return -1;
            double mean = measures[at + 1] / (double)n;
            return Av1NoiseModel.Wide(measures[at + 2], measures[at + 3]) / n - mean * mean;
        }
    }

    /// <summary>Frees the buffers.</summary>
    public void Dispose()
    {
        _samples?.Dispose(); _noise?.Dispose(); _fits?.Dispose(); _features?.Dispose(); _measures?.Dispose(); _list?.Dispose(); _products?.Dispose(); _sums?.Dispose();
        _tables?.Dispose(); _work?.Dispose(); _planesOut?.Dispose();
    }
}

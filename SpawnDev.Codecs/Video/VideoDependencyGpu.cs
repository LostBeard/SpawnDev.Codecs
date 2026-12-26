// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Quantizers by what the pictures to come need, host side (pure coordinator): VideoDependencyKernels says how. A part of a picture that many later ones repeat is coded finer, for its error is
// in all of them; one that is gone in the next picture is not. Without it a key frame has one quantizer for what stands still and for what moves.
//
// The caller says which pictures are coded after the present one, in their order, and what each is predicted from; those with frames that are coded ahead of their time too.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video;

/// <summary>The dependency of pictures to come on a picture, and quantizers from it (see the file header).</summary>
internal sealed class VideoDependencyGpu : IDisposable
{
    private readonly Accelerator _acc;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, VideoDependencyArgs, int>? _half;
    private Action<Index1D, ArrayView<int>, VideoDependencyArgs, int> _quarter = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int> _search = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int> _ownOf = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int, int> _share = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, VideoDependencyLinks> _spread = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int, int> _quantizer = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _planes, _own, _pairs, _work, _weights, _steps, _quantizers;
    private VideoDependencyArgs _a;
    private (int Width, int Height, int BitDepth, int Pictures) _for;
    private int[] _held = System.Array.Empty<int>();                                      // the picture in each slot, -1: none
    private int[] _ownFor = System.Array.Empty<int>();                                    // the threshold its coefficients were compared with, 0: not yet
    private (int Reference, int Threshold)[] _pairFor = System.Array.Empty<(int, int)>();   // two for each slot
    private (int Index, double Strength) _stepsFor;

    public VideoDependencyGpu(Accelerator accelerator) => _acc = accelerator;

    /// <summary>How much finer a part is for what depends on it: the quantizer's step is the usual one divided by its weight to the power of half of this.</summary>
    internal double Strength = 1;

    /// <summary>How much of a prediction's error counts as left by the quantizer, in what a uniform one leaves (a tenth of the step squared).</summary>
    internal double Reach = 1;

    /// <summary>The number of superblocks of 64x64 pixels of a picture.</summary>
    private int Superblocks => ((_a.Width + 63) >> 6) * ((_a.Height + 63) >> 6);
    private int Blocks => _a.Cols * _a.Rows;
    private int PlaneInts => _a.HalfW * _a.HalfH + _a.QuarterW * _a.QuarterH;

    /// <summary>After <see cref="QuantizersAsync"/>: what is added to the frame's quantizer index in each superblock.</summary>
    public ArrayView1D<int, Stride1D.Dense> Quantizers => _quantizers!.View.SubView(0, Superblocks);

    /// <summary>Pictures of this size from now on. <paramref name="pictures"/>: how many are held; those of one plan and their references must lie closer together than that.</summary>
    public async Task StartAsync(int width, int height, int bitDepth, int pictures)
    {
        if (_half == null)
        {
            var a = _acc;
            await KernelLoadBatch.TogetherAsync(a,
                async () => _quarter = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, VideoDependencyArgs, int>(VideoDependencyKernels.QuarterKernel),
                async () => _search = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int>(VideoDependencyKernels.SearchKernel),
                async () => _ownOf = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int>(VideoDependencyKernels.OwnKernel),
                async () => _share = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int, int>(VideoDependencyKernels.ShareKernel),
                async () => _spread = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, VideoDependencyLinks>(VideoDependencyKernels.SpreadKernel),
                async () => _quantizer = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, VideoDependencyArgs, int, int, int, int>(VideoDependencyKernels.QuantizerKernel),
                async () => _half = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, VideoDependencyArgs, int>(VideoDependencyKernels.HalfKernel));
        }
        System.Array.Fill(_held, -1);   // (another film: nothing of the last one)
        System.Array.Clear(_ownFor);
        System.Array.Fill(_pairFor, (-1, 0));
        if (_for == (width, height, bitDepth, pictures)) return;
        _for = default;
        await _acc.SynchronizeAsync();
        Free();
        int halfW = (width + 1) >> 1, halfH = (height + 1) >> 1;
        _a = new VideoDependencyArgs
        {
            Width = width, Height = height, HalfW = halfW, HalfH = halfH, QuarterW = (halfW + 1) >> 1, QuarterH = (halfH + 1) >> 1,
            Bytes = bitDepth > 8 ? 2 : 1, Shift = bitDepth - 8, Cols = (width + 15) >> 4, Rows = (height + 15) >> 4,
        };
        _planes = _acc.Allocate1D<int>(checked(PlaneInts * pictures));
        _own = _acc.Allocate1D<int>(checked(Blocks * VideoDependencyKernels.OwnInts * pictures));
        _pairs = _acc.Allocate1D<int>(checked(Blocks * VideoDependencyKernels.PairInts * 2 * pictures));
        _work = _acc.Allocate1D<int>(checked(Blocks * VideoDependencyKernels.WorkInts));
        _weights = _acc.Allocate1D<int>(checked(Blocks * pictures));
        _steps = _acc.Allocate1D<int>(256);
        _quantizers = _acc.Allocate1D<int>(Superblocks + 1);
        _held = Enumerable.Repeat(-1, pictures).ToArray();
        _ownFor = new int[pictures];
        _pairFor = Enumerable.Repeat((-1, 0), 2 * pictures).ToArray();
        _stepsFor = default;
        _for = (width, height, bitDepth, pictures);
    }

    private int Slot(int picture) => picture % _held.Length;

    /// <summary>The picture's planes are here.</summary>
    public bool Holds(int picture) => picture >= 0 && _held[Slot(picture)] == picture;

    /// <summary>Takes a picture's luma (samples of more than 8 bits in two bytes), in the place of the one that many pictures before it.</summary>
    public void Load(int picture, ArrayView1D<byte, Stride1D.Dense> luma)
    {
        int slot = Slot(picture), at = slot * PlaneInts;
        _half!(new Index1D(_a.HalfW * _a.HalfH), luma, _planes!.View, _a, at);
        _quarter(new Index1D(_a.QuarterW * _a.QuarterH), _planes.View, _a, at);
        _held[slot] = picture;
        _ownFor[slot] = 0;
        for (int k = 0; k < _pairFor.Length; k++)
            if (k >> 1 == slot || _pairFor[k].Reference >= 0 && Slot(_pairFor[k].Reference) == slot) _pairFor[k] = (-1, 0);
    }

    /// <summary>
    /// The quantizers of the first of <paramref name="coming"/>: the pictures from the present one on in the order they are coded, each with the pictures it is predicted from (-1: none), all of
    /// them held (<see cref="Load"/>). <paramref name="index"/>: the quantizer of a frame that nothing depends on, <paramref name="steps"/> every index's step. Returns the frame's index;
    /// <see cref="Quantizers"/> has the superblocks' differences from it.
    /// </summary>
    public async Task<int> QuantizersAsync(IReadOnlyList<(int Picture, int First, int Second)> coming, int index, IReadOnlyList<double> steps)
    {
        if (index < 1) throw new ArgumentOutOfRangeException(nameof(index), "A lossless frame has one quantizer.");
        double step = steps[index] / 8 / (1 << (_for.BitDepth - 8));
        _a.Threshold = Math.Max(1, (int)Math.Round(1.6 * step * step * Reach));   // (64 / 4 of the energy: a coefficient has half of its size at half the picture's)
        _a.LengthCost = Math.Max(2, (int)Math.Round(step / 4));
        var pacer = new LaunchPacer(_acc);
        var known = coming.Select(c => c.Picture).ToHashSet();
        _weights!.View.MemSetToZero();
        for (int k = coming.Count - 1; k > 0; k--)
        {
            var (picture, first, second) = coming[k];
            if (!known.Contains(first)) first = -1;
            if (!known.Contains(second)) second = -1;
            if (first < 0 & second < 0) continue;
            _spread(new Index1D(1), _pairs!.View, _weights.View, _a, new VideoDependencyLinks
            {
                Weights = Slot(picture) * Blocks, First = first < 0 ? -1 : Slot(first) * Blocks, Second = second < 0 ? -1 : Slot(second) * Blocks,
                FirstPair = first < 0 ? 0 : await PairAsync(picture, first, 0, pacer), SecondPair = second < 0 ? 0 : await PairAsync(picture, second, 1, pacer),
            });
            await pacer.LaunchedAsync();
        }
        var now = coming[0];
        int pair = Holds(now.First) ? await PairAsync(now.Picture, now.First, 0, pacer) : -1;
        await OwnAsync(now.Picture, pacer);
        if (_stepsFor != (index, Strength))
        {
            // from half way to the next index on
            var from = Enumerable.Repeat(int.MaxValue, 256).ToArray();
            for (int k = 0; k < index - 1 & Strength > 0; k++)
                from[k] = (int)Math.Min(int.MaxValue, VideoDependencyKernels.One * Math.Pow(steps[index] * steps[index] / (steps[index - k] * steps[index - k - 1]), 1 / Strength));
            await _acc.SynchronizeAsync();
            _steps!.CopyFromCPU(from);
            _stepsFor = (index, Strength);
        }
        _quantizer(new Index1D(1), _own!.View, _pairs!.View, _weights.View, _steps!.View, _quantizers!.View, _a, Slot(now.Picture) * Blocks * VideoDependencyKernels.OwnInts, pair, Slot(now.Picture) * Blocks, index);
        return (await _quantizers.CopyToHostAsync())[Superblocks];
    }

    /// <summary>The picture's own coefficients, for the present threshold.</summary>
    private async Task OwnAsync(int picture, LaunchPacer pacer)
    {
        if (!Holds(picture)) throw new InvalidOperationException($"Picture {picture} is not held.");
        int slot = Slot(picture);
        if (_ownFor[slot] == _a.Threshold) return;
        _ownOf(new Index1D(Blocks), _planes!.View, _own!.View, _work!.View, _a, slot * PlaneInts, slot * Blocks * VideoDependencyKernels.OwnInts);
        await pacer.LaunchedAsync();
        _ownFor[slot] = _a.Threshold;
    }

    /// <summary>The vectors and shares of a picture into one of its references (<paramref name="which"/>: its first or second), for the present threshold; returns where they are.</summary>
    private async Task<int> PairAsync(int picture, int reference, int which, LaunchPacer pacer)
    {
        await OwnAsync(picture, pacer);
        if (!Holds(reference)) throw new InvalidOperationException($"Picture {reference} is not held.");
        int slot = Slot(picture), pair = 2 * slot + which, at = pair * Blocks * VideoDependencyKernels.PairInts;
        if (_pairFor[pair] == (reference, _a.Threshold)) return at;
        if (_pairFor[pair].Reference != reference)
        {
            _search(new Index1D(Blocks), _planes!.View, _pairs!.View, _a, slot * PlaneInts, Slot(reference) * PlaneInts, at);
            await pacer.LaunchedAsync();
        }
        _share(new Index1D(Blocks), _planes!.View, _own!.View, _pairs!.View, _work!.View, _a, slot * PlaneInts, Slot(reference) * PlaneInts, slot * Blocks * VideoDependencyKernels.OwnInts, at);
        await pacer.LaunchedAsync();
        _pairFor[pair] = (reference, _a.Threshold);
        return at;
    }

    /// <summary>The weights of a picture's blocks of 16x16 after <see cref="QuantizersAsync"/>, 256 for one that nothing depends on (diagnostics, tests).</summary>
    internal async Task<int[]> ReadWeightsAsync(int picture) =>
        (await _weights!.CopyToHostAsync()).Skip(Slot(picture) * Blocks).Take(Blocks).Select(w => w + VideoDependencyKernels.One).ToArray();

    private void Free()
    {
        foreach (var buffer in new[] { _planes, _own, _pairs, _work, _weights, _steps, _quantizers }) buffer?.Dispose();
        _planes = _own = _pairs = _work = _weights = _steps = _quantizers = null;
    }

    public void Dispose() => Free();
}

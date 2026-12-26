// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The pictures of hidden frames averaged with those around them in time, host side (pure coordinator): Av1SmoothingKernels, with this encoder's motion search and the decoder's prediction. And
// what else needs the picture's noise: the price of a bit in lossless frames.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Video.Av1;

internal sealed partial class Av1InterFrameEncoderGpu
{
    private Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>? _noise;
    private Action<Index1D, ArrayView<int>, ArrayView<long>, int, int> _noiseSum = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _neighbour = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>> _smoothStart = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int> _smoothAdd = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<byte>, int, int> _smoothEnd = null!;
    private MemoryBuffer1D<int, Stride1D.Dense>? _smoothSums, _noiseRows;
    private MemoryBuffer1D<long, Stride1D.Dense>? _noiseSums;

    /// <summary>
    /// How different the samples can be that <c>SmoothAsync</c> averages: this many times what their noise and the quantizer explain.
    /// </summary>
    internal double SmoothingStrength = 1;

    /// <summary>
    /// Above 0, instead of <see cref="SmoothingStrength"/>: as different as libaom's temporal filter lets them be, times this. That is far more (half the weight at a mean squared difference of 34 for a
    /// picture with little noise, where the other rule has 4 at a step of 27), and all but the same at every quantizer.
    /// </summary>
    internal double SmoothingWidth;

    /// <summary>The noise the last smoothed picture was estimated to have: its standard deviation, in 8-bit samples (diagnostics).</summary>
    internal double LastNoise { get; private set; }

    /// <summary>
    /// Lossless frames: a bit, as a quantizer step that would make it worth as much, in standard deviations of the picture's noise. What a lossless frame costs grows with the logarithm of the
    /// differences d that its prediction leaves: 1 / (d ln 2) bits for each more, so a bit is worth 0.69 d. The noise of two pictures makes a mean d of 1.13 sigma; the choices take a bit for an eighth of
    /// <c>AcStep</c>. 0: the step of quantizer index 0, with which vectors count as almost free.
    /// </summary>
    internal double LosslessNoiseStep = 8 * 0.69 * 1.13;

    private async Task LoadNoiseAsync()
    {
        if (_noise != null) return;
        Action<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams> noise = null!;
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => noise = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams>(Av1SmoothingKernels.NoiseKernel),
            async () => _noiseSum = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<long>, int, int>(Av1InterEncodeKernels.ErrorSumKernel));
        _noise = noise;
    }

    /// <summary>The standard deviation of the noise in <c>_source</c>'s luma, in its own samples.</summary>
    private async Task<double> NoiseAsync()
    {
        await LoadNoiseAsync();
        int height = _p.Height;
        _noiseRows ??= _acc.Allocate1D<int>(2 * height);
        _noiseSums ??= _acc.Allocate1D<long>(2);
        _noise!(new Index1D(height), _source!.View, _noiseRows.View, _p);
        _noiseSum(new Index1D(2), _noiseRows.View, _noiseSums.View, 0, height);
        long[] noise = await _noiseSums.CopyToHostAsync();
        // too few samples away from edges say nothing
        return noise[1] < _p.Width * height / 64 ? 0 : Math.Sqrt(Math.PI / 2) * noise[0] / (6.0 * noise[1]);
    }

    /// <summary>The quantizer step that the choices between vectors, references and block sizes weigh their bits with.</summary>
    private async Task<int> ChoiceStepAsync(int baseQIndex)
    {
        int step = AcStep(baseQIndex);
        if (baseQIndex == 0 & LosslessNoiseStep > 0) step = Math.Max(step, (int)(LosslessNoiseStep * await NoiseAsync()));
        return TransformedCosts ? Math.Max(1, (int)(step * TransformedSteps)) : step;
    }

    private bool _smoothingLoaded;

    private async Task LoadSmoothingAsync()
    {
        if (_smoothingLoaded) return;
        await LoadNoiseAsync();
        await KernelLoadBatch.TogetherAsync(_acc,
            async () => _neighbour = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1SmoothingKernels.NeighbourKernel),
            async () => _smoothStart = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(Av1SmoothingKernels.StartKernel),
            async () => _smoothAdd = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, Av1FrameSeqEncodeParams, int>(Av1SmoothingKernels.AddKernel),
            async () => _smoothEnd = await _acc.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<byte>, int, int>(Av1SmoothingKernels.EndKernel));
        _smoothingLoaded = true;
    }

    /// <summary>
    /// The picture in <paramref name="y"/>, <paramref name="u"/>, <paramref name="v"/>, averaged with the pictures <paramref name="others"/>, which <paramref name="load"/> puts into the same
    /// planes one after the other: for a frame that is to be coded ahead at <paramref name="baseQIndex"/>. Needs <see cref="FramesAhead"/>, whose free slot it works in; what the encoder knows of
    /// the frames so far stays. A lossless frame's picture is left as it is, and with super-resolution every one. Of a stream without colour only the luma is averaged: its chroma planes, which nothing reads, keep what was loaded last.
    /// </summary>
    internal async Task SmoothAsync(ArrayView1D<byte, Stride1D.Dense> y, ArrayView1D<byte, Stride1D.Dense> u, ArrayView1D<byte, Stride1D.Dense> v, int width, int height, int baseQIndex,
        Av1TileLayout tiles, IReadOnlyList<int> others, Func<int, Task> load)
    {
        if (baseQIndex == 0 | others.Count == 0 | Format.SuperResolution != 0 | Resize != 0) return;   // (what is coded of a picture is another one)
        await StartAsync(width, height, baseQIndex, tiles);
        if (_slotCount == 1) throw new InvalidOperationException("Pictures are smoothed for frames that are coded ahead (FramesAhead).");
        await LoadSmoothingAsync();
        int planes = Format.Monochrome ? 1 : 3, luma = width * height, chroma = _p.ChromaWidth * _p.ChromaHeight, samples = luma + (planes - 1) * chroma;
        _smoothSums ??= _acc.Allocate1D<int>(2L * samples);
        TakePlanes(y, u, v);
        double sigma = await NoiseAsync(), step = AcStep(baseQIndex) / 8.0;
        LastNoise = sigma / (1 << (_p.BitDepth - 8));
        // two pictures' noise makes a mean squared difference of 2 sigma^2, which should still count for a good half; an eighth of a quantizer step is not seen anyway
        double squared = SmoothingStrength * (8 * sigma * sigma + step * step / 64), unit = 1 << (_p.BitDepth - 8), fine = step / unit / 10;
        // libaom's weight, exp(-e / 20 n) with n = 0.5 + ln(2 sigma + 5), less below a step of 10, is a half where e is 13.9 n; the biweight function where it is 0.293 of its limit
        if (SmoothingWidth > 0) squared = SmoothingWidth * 47.3 * (0.5 + Math.Log(2 * LastNoise + 5)) * Math.Min(1, fine * fine) * unit * unit;
        int limit = (int)Math.Min(4 * squared, Av1SmoothingKernels.MostLimit);
        if (limit < 1) return;
        SourcePyramid();
        _smoothStart(new Index1D(samples), _source!.View, _smoothSums.View);
        int slot = FreeSlot(_references), newMvCost = AcStep(baseQIndex) * 3 / 2;
        PlaceReferences(_references with { Last = slot, Older = slot, Ahead = System.Array.Empty<int>(), Key = -1 });   // the next frame places its own again
        foreach (int other in others)
        {
            await _acc.SynchronizeAsync();   // before the planes get other samples
            await load(other);
            for (int plane = 0; plane < planes; plane++)
                _neighbour(new Index1D((_p.ReconWidth >> Av1InterEncodeKernels.SsX(_p, plane)) * (_p.ReconHeight >> Av1InterEncodeKernels.SsY(_p, plane))), plane == 0 ? y : plane == 1 ? u : v,
                    Slot(slot), _p, plane);
            SearchMotion(Slot(slot), newMvCost, units: false);
            PlaceBlocks();
            for (int plane = 0; plane < planes; plane++) Predict(plane);
            _smoothAdd(new Index1D(samples), _source.View, _frame!.View, _smoothSums.View, _p, limit);
        }
        await _acc.SynchronizeAsync();
        for (int plane = 0; plane < planes; plane++)
            _smoothEnd(new Index1D(plane == 0 ? luma : chroma), _smoothSums.View, plane == 0 ? y : plane == 1 ? u : v, plane == 0 ? _p.YPlaneOff : plane == 1 ? _p.UPlaneOff : _p.VPlaneOff, _p.BitDepth);
    }

    /// <summary>The same for planes on the host: picture <paramref name="index"/> of those <paramref name="picture"/> gives, averaged with <paramref name="others"/>.</summary>
    internal async Task<(byte[] Y, byte[] U, byte[] V)> SmoothAsync(Func<int, (byte[] Y, byte[] U, byte[] V)> picture, int index, IReadOnlyList<int> others, int width, int height, int baseQIndex,
        Av1TileLayout tiles)
    {
        var own = picture(index);
        using var y = _acc.Allocate1D(own.Y);
        using var u = _acc.Allocate1D(own.U);
        using var v = _acc.Allocate1D(own.V);
        await SmoothAsync(y.View, u.View, v.View, width, height, baseQIndex, tiles, others, other =>
        {
            var planes = picture(other);
            DeviceTransfer.Upload(y.View, planes.Y);
            DeviceTransfer.Upload(u.View, planes.U);
            DeviceTransfer.Upload(v.View, planes.V);
            return Task.CompletedTask;
        });
        return (await y.CopyToHostAsync(), await u.CopyToHostAsync(), await v.CopyToHostAsync());
    }

    private void DisposeSmoothing()
    {
        _smoothSums?.Dispose(); _noiseRows?.Dispose(); _noiseSums?.Dispose();
        _smoothSums = _noiseRows = null;
        _noiseSums = null;
    }
}

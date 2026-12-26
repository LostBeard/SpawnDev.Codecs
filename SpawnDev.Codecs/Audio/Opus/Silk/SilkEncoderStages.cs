// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// One SILK encoder: its buffers, and the order in which SilkEncoderGpu's kernels run for a call of silk_Encode. Which ones run follows from the call alone (its length, its
// channels, whether it is a prefill), so nothing is read back in between; what the Opus layer has to know afterwards is one read of a few ints.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

/// <summary>A SILK encoder on an accelerator (libopus silk_encoder with silk_Encode).</summary>
internal sealed class SilkEncoderStages : IDisposable
{
    /// <summary>A call of silk_Encode: silk_EncControlStruct's inputs and the arguments. Rates in Hz; Activity: 1, 0 for a frame without anything in it, -1 if SILK decides.</summary>
    internal struct Call
    {
        public int PcmAt, Samples, Prefill, ChannelsApi, ChannelsInternal, MaxRate, MinRate, DesiredRate, BitRate, LossPercent, Complexity, MaxBits, OutAt, Storage, Activity;
        public bool LbrrCoded, Dtx, Cbr, ToMono, OpusCanSwitch, ReducedDependency;
    }

    // The kernels of an accelerator, shared by its encoders. The two quantizers and the redundant frames' kernel load when they are needed first: most streams need one of the three.
    private sealed class Kernels
    {
        public Task? Main, Plain, Delayed, Redundant;
        public Action<Index1D, ArrayView<int>> Reset = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> Start = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> Input = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>> Redundancy = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int> Decide = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> Pitch = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int> Shape = null!, Predict = null!, Filter = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int> Quantize = null!, QuantizeDelayed = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>> End = null!;
    }

    private static readonly ConditionalWeakTable<Accelerator, Kernels> s_kernels = new();

    private readonly Accelerator _accelerator;
    private readonly Kernels _k;
    private readonly int _apiRate;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _state, _work, _tables, _ctl;
    private readonly int[] _ctlHost = new int[(int)SilkEncoderGpu.Ctl.Count];
    private bool _redundancy;                                                                 // the last packet may have left redundant frames for the next one

    /// <summary>An encoder for input at <paramref name="apiRate"/>. <see cref="Reset"/> comes before the first call.</summary>
    public SilkEncoderStages(Accelerator accelerator, int apiRate)
    {
        _accelerator = accelerator;
        _apiRate = apiRate;
        _k = s_kernels.GetValue(accelerator, _ => new Kernels());
        _state = accelerator.Allocate1D<int>(SilkEncoderGpu.StateInts);
        _work = accelerator.Allocate1D<int>(SilkEncoderGpu.WorkInts);
        _ctl = accelerator.Allocate1D<int>((int)SilkEncoderGpu.Ctl.Count);
        _tables = accelerator.Allocate1D(SilkEncoderTab.Build());
    }

    /// <summary>The work view: <see cref="SilkEncoderGpu.Info"/> at its start and the range coder at <see cref="SilkEncoderGpu.RangeCoderAt"/> after a call.</summary>
    public ArrayView1D<int, Stride1D.Dense> Work => _work.View;

    /// <summary>The state view, for tests.</summary>
    internal ArrayView1D<int, Stride1D.Dense> State => _state.View;

    /// <summary>Tests hang in here what is to happen after a stage: its name, the block and the channel (-1: all). The stage's values are in <see cref="State"/> and <see cref="Work"/>.</summary>
    internal Action<string, int, int>? StageDone { get; set; }

    /// <summary>Load what calls of this complexity need; <paramref name="redundant"/>: with redundant frames (in-band FEC).</summary>
    public async Task EnsureKernelsAsync(int complexity, bool redundant)
    {
        await Once(ref _k.Main, LoadMainAsync);
        if (complexity < 2) await Once(ref _k.Plain, LoadPlainAsync);
        else await Once(ref _k.Delayed, LoadDelayedAsync);
        if (redundant) await Once(ref _k.Redundant, LoadRedundantAsync);
    }

    private Task Once(ref Task? load, Func<Task> run)
    {
        lock (_k)
        {
            if (load == null || load.IsFaulted || load.IsCanceled) load = KernelLoadBatch.RunAsync(_accelerator, run);
            return load;
        }
    }

    private async Task LoadMainAsync()
    {
        var a = _accelerator;
        _k.Reset = await KernelLoadTrace.Timed("SilkResetKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(SilkEncoderGpu.ResetKernel));
        _k.Start = await KernelLoadTrace.Timed("SilkStartKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(SilkEncoderGpu.StartKernel));
        _k.Input = await KernelLoadTrace.Timed("SilkInputKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(SilkEncoderGpu.InputKernel));
        _k.Decide = await KernelLoadTrace.Timed("SilkDecideKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int>(SilkEncoderGpu.DecideKernel));
        _k.Pitch = await KernelLoadTrace.Timed("SilkPitchKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(SilkEncoderGpu.PitchKernel));
        _k.Shape = await KernelLoadTrace.Timed("SilkShapeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(SilkEncoderGpu.ShapeKernel));
        _k.Predict = await KernelLoadTrace.Timed("SilkPredictKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(SilkEncoderGpu.PredictKernel));
        _k.Filter = await KernelLoadTrace.Timed("SilkFilterKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int>(SilkEncoderGpu.FilterKernel));
        _k.End = await KernelLoadTrace.Timed("SilkEndKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(SilkEncoderGpu.EndKernel));
    }

    private async Task LoadPlainAsync() => _k.Quantize = await KernelLoadTrace.Timed("SilkQuantizeKernel",
        _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(SilkEncoderGpu.QuantizeKernel));

    private async Task LoadDelayedAsync() => _k.QuantizeDelayed = await KernelLoadTrace.Timed("SilkQuantizeDelayedKernel",
        _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, int, int>(SilkEncoderGpu.QuantizeDelayedKernel));

    private async Task LoadRedundantAsync() => _k.Redundancy = await KernelLoadTrace.Timed("SilkRedundancyKernel",
        _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<byte>>(SilkEncoderGpu.RedundancyKernel));

    /// <summary>silk_InitEncoder.</summary>
    public void Reset()
    {
        _k.Reset(1, _state.View);
        _redundancy = false;
    }

    /// <summary>
    /// silk_Encode: <see cref="Call.Samples"/> samples (10, 20, 40 or 60 ms) of <paramref name="pcm"/> into <paramref name="output"/> from <see cref="Call.OutAt"/> on, without the range
    /// coder's end; for a prefill 10 ms and no output.
    /// </summary>
    public void Encode(in Call call, ArrayView<short> pcm, ArrayView<byte> output)
    {
        int ms = call.Samples * 1000 / _apiRate, blocks = ms <= 20 ? 1 : ms / 20;
        bool prefill = call.Prefill != 0;
        void Set(SilkEncoderGpu.Ctl at, int value) => _ctlHost[(int)at] = value;
        Set(SilkEncoderGpu.Ctl.PcmAt, call.PcmAt);
        Set(SilkEncoderGpu.Ctl.Prefill, call.Prefill);
        Set(SilkEncoderGpu.Ctl.Activity, call.Activity);
        Set(SilkEncoderGpu.Ctl.ApiRate, _apiRate);
        Set(SilkEncoderGpu.Ctl.ChannelsApi, call.ChannelsApi);
        Set(SilkEncoderGpu.Ctl.ChannelsInternal, call.ChannelsInternal);
        Set(SilkEncoderGpu.Ctl.MaxRate, call.MaxRate);
        Set(SilkEncoderGpu.Ctl.MinRate, call.MinRate);
        Set(SilkEncoderGpu.Ctl.DesiredRate, call.DesiredRate);
        Set(SilkEncoderGpu.Ctl.PayloadMs, ms);
        Set(SilkEncoderGpu.Ctl.BitRate, call.BitRate);
        Set(SilkEncoderGpu.Ctl.LossPercent, call.LossPercent);
        Set(SilkEncoderGpu.Ctl.Complexity, call.Complexity);
        Set(SilkEncoderGpu.Ctl.LbrrCoded, call.LbrrCoded ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.Dtx, call.Dtx ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.Cbr, call.Cbr ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.MaxBits, call.MaxBits);
        Set(SilkEncoderGpu.Ctl.ToMono, call.ToMono ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.OpusCanSwitch, call.OpusCanSwitch ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.ReducedDependency, call.ReducedDependency ? 1 : 0);
        Set(SilkEncoderGpu.Ctl.OutAt, call.OutAt);
        Set(SilkEncoderGpu.Ctl.Storage, call.Storage);
        _ctl.View.CopyFromCPU(_ctlHost);

        ArrayView<int> ctl = _ctl.View, st = _state.View, w = _work.View, tab = _tables.View;
        _k.Start(1, ctl, st, w, tab);
        for (int b = 0; b < blocks; b++)
        {
            _k.Input(1, ctl, pcm, st, w, tab, b);
            if (b == 0 && !prefill && _redundancy) _k.Redundancy(1, ctl, st, w, tab, output);
            _k.Decide(1, ctl, st, w, tab, output, b);
            StageDone?.Invoke("Decide", b, -1);
            for (int n = 0; n < call.ChannelsInternal; n++)
            {
                _k.Pitch(1, ctl, st, w, tab, b, n);
                if (prefill) continue;
                StageDone?.Invoke("Pitch", b, n);
                _k.Shape(1, st, w, tab, n);
                StageDone?.Invoke("Shape", b, n);
                _k.Predict(1, st, w, tab, n);
                StageDone?.Invoke("Predict", b, n);
                _k.Filter(1, st, w, tab, n);
                StageDone?.Invoke("Filter", b, n);
                (call.Complexity < 2 ? _k.Quantize : _k.QuantizeDelayed)(1, ctl, st, w, tab, output, b, n);
                StageDone?.Invoke("Quantize", b, n);
            }
        }
        _k.End(1, ctl, st, w, output);
        _redundancy = !prefill && call.LbrrCoded;                                             // a prefill has started the channels over
    }

    /// <summary>What the last call has decided (<see cref="SilkEncoderGpu.Info"/>).</summary>
    public Task<int[]> ReadInfoAsync() => _work.View.SubView(0, (int)SilkEncoderGpu.Info.Count).CopyToHostAsync();

    /// <inheritdoc/>
    public void Dispose()
    {
        _state.Dispose();
        _work.Dispose();
        _tables.Dispose();
        _ctl.Dispose();
    }
}

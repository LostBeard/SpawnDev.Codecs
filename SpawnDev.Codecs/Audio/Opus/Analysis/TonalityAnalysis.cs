// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The host's half of libopus 1.5.2's tonality analysis (src/analysis.c): when TonalityGpu's kernels run, the last hundred steps, and what they say together about the next frame
// (tonality_get_info). The numbers are SoftFloat's here too, so that every runtime gets the same.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus.Celt;
using SpawnDev.ILGPU;
using System.Runtime.CompilerServices;
using static SpawnDev.Codecs.Audio.Opus.SoftFloat;

namespace SpawnDev.Codecs.Audio.Opus.Analysis;

/// <summary>What the analysis says about a frame (libopus AnalysisInfo).</summary>
internal struct TonalityInfo
{
    /// <summary>There is something to go by.</summary>
    public bool Valid;
    public SoftFloat Tonality, TonalitySlope, Activity, Music, MusicMin, MusicMax, Speech, MaxPitchRatio;
    /// <summary>Up to 20 (above 12 kHz).</summary>
    public int Bandwidth;
    /// <summary>19 of them, in 1/64; null if not <see cref="Valid"/>.</summary>
    public int[]? LeakBoost;
}

/// <summary>The tonality analysis of one encoder's input.</summary>
internal sealed class TonalityAnalysis : IDisposable
{
    // the info view: a frame's loudest sample and energy, then what each step found
    private const int History = 100, StepsAt = 2;

    private sealed class Kernels
    {
        public Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, OpusEncoderGpu.HeardPart> Input = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, CeltModeGpu> Spectrum = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>> Bins = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int> Bands = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> Neurons = null!;
        public Action<Index1D, ArrayView<short>, ArrayView<int>, int> Energy = null!;
    }

    private static readonly ConditionalWeakTable<Accelerator, Task<Kernels>> s_kernels = new();

    private readonly int _rate, _channels;
    private readonly CeltModeGpu _mode;
    private readonly Kernels _k;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _state, _work, _tables, _info;

    private readonly TonalityInfo[] _history = new TonalityInfo[History];
    private int _filled = TonalityGpu.BufferSize - TonalityGpu.Step, _count, _write, _read, _readPart;
    private int _ahead;                                                                       // so many samples behind the last packet are analysed already
    private bool _started;

    private TonalityAnalysis(Accelerator accelerator, Kernels kernels, CeltModeGpu mode, int rate, int channels)
    {
        _k = kernels;
        _mode = mode;
        _rate = rate;
        _channels = channels;
        _state = accelerator.Allocate1D<int>(TonalityGpu.StateInts);
        _work = accelerator.Allocate1D<int>(TonalityGpu.WorkInts);
        _tables = accelerator.Allocate1D(TonalityTables.Build());
        _info = accelerator.Allocate1D<int>(StepsAt + History * (int)TonalityGpu.Info.Count);
        _state.MemSetToZero();
    }

    /// <summary>An analysis of input at 16, 24 or 48 kHz; <paramref name="mode"/> has the FFT's tables.</summary>
    public static async Task<TonalityAnalysis> CreateAsync(Accelerator accelerator, CeltModeGpu mode, int rate, int channels)
    {
        Task<Kernels> load;
        lock (s_kernels)
        {
            if (s_kernels.TryGetValue(accelerator, out var known) && !known.IsFaulted && !known.IsCanceled) load = known;
            else
            {
                load = LoadAsync(accelerator);
                s_kernels.AddOrUpdate(accelerator, load);
            }
        }
        return new TonalityAnalysis(accelerator, await load, mode, rate, channels);
    }

    private static async Task<Kernels> LoadAsync(Accelerator a)
    {
        var k = new Kernels();
        await KernelLoadBatch.RunAsync(a, async () =>
        {
            k.Input = await KernelLoadTrace.Timed("TonalityInputKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, OpusEncoderGpu.HeardPart>(TonalityGpu.InputKernel));
            k.Spectrum = await KernelLoadTrace.Timed("TonalitySpectrumKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, CeltModeGpu>(TonalityGpu.SpectrumKernel));
            k.Bins = await KernelLoadTrace.Timed("TonalityBinsKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>>(TonalityGpu.BinsKernel));
            k.Bands = await KernelLoadTrace.Timed("TonalityBandsKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int, int>(TonalityGpu.BandsKernel));
            k.Neurons = await KernelLoadTrace.Timed("TonalityNeuronsKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(TonalityGpu.NeuronsKernel));
            k.Energy = await KernelLoadTrace.Timed("FrameEnergyKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, int>(FrameEnergyKernel));
        });
        return k;
    }

    /// <summary>
    /// The next <paramref name="samples"/> of the input, and what is new of the sound behind them in <paramref name="heard"/> (run_analysis without its answer, which is <see cref="Next"/>'s).
    /// Returns the largest of the samples and their energy (compute_frame_energy).
    /// </summary>
    public async Task<(int Loudest, int Energy)> AddAsync(ArrayView<short> pcm, int samples, int lsbDepth, OpusEncoderGpu.HeardInput heard)
    {
        int steps = 0, size = (int)TonalityGpu.Info.Count, most = Math.Min((History - 5) * _rate / 50, heard.Samples & ~1);
        for (int at = _ahead; at < most; at += _rate / 50)
        {
            int length = Math.Min(_rate / 50, most - at);
            // in samples at 24 kHz
            var part = new OpusEncoderGpu.HeardPart
            {
                First = heard.First, Second = heard.Second, Stride = heard.Stride, Rate = _rate, Filled = _filled,
                Offset = _rate == 48000 ? at / 2 : _rate == 16000 ? 3 * at / 2 : at, Length = _rate == 48000 ? length / 2 : _rate == 16000 ? 3 * length / 2 : length,
            };
            part.Full = _filled + part.Length >= TonalityGpu.BufferSize ? 1 : 0;
            _started = true;
            _k.Input(1, heard.Pcm, _state.View, _work.View, part);
            _filled += part.Length;
            if (part.Full == 0) continue;
            _filled -= TonalityGpu.Step;
            int infoAt = StepsAt + steps++ * size;
            _k.Spectrum(1, _work.View, _tables.View, _mode);
            _k.Bins(TonalityGpu.Step / 2, _state.View, _work.View);
            _k.Bands(1, _state.View, _work.View, _tables.View, _info.View, infoAt, _rate, lsbDepth);
            _k.Neurons(TonalityGpu.Pass0, _state.View, _work.View, _tables.View, _info.View, infoAt, 0);
            _k.Neurons(TonalityGpu.PassGates, _state.View, _work.View, _tables.View, _info.View, infoAt, 1);
            _k.Neurons(TonalityGpu.PassState, _state.View, _work.View, _tables.View, _info.View, infoAt, 2);
            _k.Neurons(TonalityGpu.PassOut, _state.View, _work.View, _tables.View, _info.View, infoAt, 3);
        }
        _ahead = most - samples;
        _k.Energy(1, pcm, _info.View, samples * _channels);
        var found = await _info.View.SubView(0, StepsAt + steps * size).CopyToHostAsync();
        for (int s = 0; s < steps; s++) Remember(found.AsSpan(StepsAt + s * size, size));
        return (found[0], found[1]);
    }

    /// <summary>The largest sample of a frame, and its energy (compute_frame_energy).</summary>
    public async Task<(int Loudest, int Energy)> FrameEnergyAsync(ArrayView<short> pcm, int samples)
    {
        _k.Energy(1, pcm, _info.View, samples * _channels);
        var e = await _info.View.SubView(0, StepsAt).CopyToHostAsync();
        return (e[0], e[1]);
    }

    private void Remember(ReadOnlySpan<int> info)
    {
        int now = _write;
        _write = Later(_write, 1);
        if (info[(int)TonalityGpu.Info.Valid] == 2)
        {
            _history[now] = _history[Later(now, -1)];                                        // silence: as before
            return;
        }
        SoftFloat Get(TonalityGpu.Info at, ReadOnlySpan<int> from) => new(from[(int)at]);
        _count = Math.Min(_count + 1, 10000);
        _history[now] = new TonalityInfo
        {
            Valid = true,
            Tonality = Get(TonalityGpu.Info.Tonality, info),
            TonalitySlope = Get(TonalityGpu.Info.TonalitySlope, info),
            Activity = Get(TonalityGpu.Info.Activity, info),
            Music = Get(TonalityGpu.Info.Music, info),
            Speech = Get(TonalityGpu.Info.Speech, info),
            MaxPitchRatio = Get(TonalityGpu.Info.MaxPitchRatio, info),
            Bandwidth = info[(int)TonalityGpu.Info.Bandwidth],
            LeakBoost = info.Slice((int)TonalityGpu.Info.LeakBoost, 19).ToArray(),
        };
    }

    private static int Later(int at, int by) => (at + by + History) % History;

    /// <summary>Where <see cref="Next"/> reads, to go back there: a packet of several frames asks for all of it first and then for each frame.</summary>
    public (int Read, int Part) Position
    {
        get => (_read, _readPart);
        set => (_read, _readPart) = value;
    }

    /// <summary>What is known about the next <paramref name="samples"/> (tonality_get_info).</summary>
    public TonalityInfo Next(int samples)
    {
        int pos = _read, ahead = _write - _read;
        if (ahead < 0) ahead += History;
        _readPart += samples / (_rate / 400);
        while (_readPart >= 8)
        {
            _readPart -= 8;
            _read++;
        }
        if (_read >= History) _read -= History;
        // a long frame goes by its second step
        if (samples > _rate / 50 && pos != _write) pos = Later(pos, 1);
        if (pos == _write) pos--;
        if (pos < 0) pos = History - 1;
        int first = pos;
        var info = _history[pos];
        if (!info.Valid) return info;

        SoftFloat most = info.Tonality, sum = info.Tonality;
        int steps = 1, span = 6;
        for (int i = 0; i < 3; i++)
        {
            pos = Later(pos, 1);
            if (pos == _write) break;
            most = Max(most, _history[pos].Tonality);
            sum += _history[pos].Tonality;
            steps++;
            info.Bandwidth = Math.Max(info.Bandwidth, _history[pos].Bandwidth);
            span--;
        }
        pos = first;
        for (int i = 0; i < span; i++)
        {
            pos = Later(pos, -1);
            if (pos == _write) break;
            info.Bandwidth = Math.Max(info.Bandwidth, _history[pos].Bandwidth);
        }
        info.Tonality = Max(sum / From(steps), most - .2f);

        // the chance of music: the mean by activity, and how far it could go if the coder changed at some later step
        int m = first, v = first;
        if (ahead > 15)
        {
            m = Later(m, 5);
            v = Later(v, 1);
        }
        SoftFloat least = 1f, largest = 0f, active = _history[v].Speech, weight = Max(.1f, active), mean = Max(.1f, active) * _history[m].Music;
        while (true)
        {
            m = Later(m, 1);
            if (m == _write) break;
            v = Later(v, 1);
            if (v == _write) break;
            var there = _history[v].Speech;
            least = Min((mean - 10f * (active - there)) / weight, least);
            largest = Max((mean + 10f * (active - there)) / weight, largest);
            weight += Max(.1f, there);
            mean += Max(.1f, there) * _history[m].Music;
        }
        info.Music = mean / weight;
        least = Max(Min(info.Music, least), 0f);
        largest = Min(Max(info.Music, largest), 1f);
        // with little to look ahead at, the past says how far it goes
        if (ahead < 10)
        {
            SoftFloat min = least, max = largest;
            pos = first;
            for (int i = 0; i < Math.Min(_count - 1, 15); i++)
            {
                pos = Later(pos, -1);
                min = Min(min, _history[pos].Music);
                max = Max(max, _history[pos].Music);
            }
            min = Max(0f, min - .1f * active);
            max = Min(1f, max + .1f * active);
            least += (1f - .1f * From(ahead)) * (min - least);
            largest += (1f - .1f * From(ahead)) * (max - largest);
        }
        info.MusicMin = least;
        info.MusicMax = largest;
        return info;
    }

    /// <summary>Start over (tonality_analysis_reset).</summary>
    public void Reset()
    {
        if (!_started) return;
        _started = false;
        _state.MemSetToZero();
        Array.Clear(_history);
        _filled = TonalityGpu.BufferSize - TonalityGpu.Step;
        _count = _write = _read = _readPart = _ahead = 0;
    }

    // compute_frame_energy and celt_maxabs16
    private static void FrameEnergyKernel(Index1D _, ArrayView<short> pcm, ArrayView<int> result, int length)
    {
        int high = 0, low = 0, energy = 0;
        for (int k = 0; k < length; k++)
        {
            int x = pcm[k];
            if (x > high) high = x;
            if (x < low) low = x;
        }
        int loudest = high > -low ? high : -low;
        int shift = 2 * CeltOps.celt_ilog2(1 + loudest) + CeltOps.celt_ilog2(length) - 28;
        if (shift < 0) shift = 0;
        for (int k = 0; k < length; k++) energy += (pcm[k] * pcm[k]) >> shift;
        result[0] = loudest;
        result[1] = energy / length << shift;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _state.Dispose();
        _work.Dispose();
        _tables.Dispose();
        _info.Dispose();
    }
}

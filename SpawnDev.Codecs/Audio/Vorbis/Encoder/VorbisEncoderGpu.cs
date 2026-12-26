// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// Sound -> Vorbis packets on the accelerator, with all that libvorbis 1.3.7 does and decides (VorbisEncoderKernels has the port). The host derives the setup and the tables, allocates, launches
// and reads back twice for each segment of about three seconds of stereo: how the sound is cut into blocks, and the packets. Samples never come back.

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using K = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderKernels;
using T = SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderTab;

namespace SpawnDev.Codecs.Audio.Vorbis;

/// <summary>A Vorbis packet: its bytes, where the sound ends after it (samples of one channel from the start: the granule position of Ogg), and whether it is the last one.</summary>
public sealed record EncodedVorbisPacket(byte[] Data, long GranulePosition, bool IsLast)
{
    /// <summary>The samples of one channel that a decoder gives for the packet: a quarter of its block and of the one before it; none for the first packet. The last one's can go past the
    /// end of the sound (<see cref="GranulePosition"/>).</summary>
    public int Duration { get; init; }
}

/// <summary>
/// The Vorbis encoder: libvorbis 1.3.7's, on the accelerator. Interleaved float samples go in as they come (<see cref="EncodeAsync"/>), the end is <see cref="FinishAsync"/>; both return the packets
/// that are ready. A decoder needs <see cref="IdentificationHeader"/>, <see cref="CommentHeader"/> and <see cref="SetupHeader"/> before them. How the sound is split over the calls does not matter.
/// <see cref="OggVorbisEncoder"/> makes a file of it.
/// </summary>
public sealed class VorbisEncoderGpu : IDisposable
{
    // Lines of all channels in a segment, and of one channel at the most (sums over the lines of a channel stay in a thread's reach)
    private const int SegmentValues = 1 << 18, MostLines = 1 << 17;
    // Floats of working memory for all threads of a launch, and threads at the most
    private const int ScratchFloats = 1 << 21, MostThreads = 256;

    private readonly Accelerator _accelerator;
    private readonly VorbisEncoderSetup _setup;
    private readonly int _channels, _short, _long, _curves, _lines, _slots, _capacity;
    private readonly int[] _ints;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _it, _b, _q, _packets;
    private readonly MemoryBuffer1D<float, Stride1D.Dense> _ft, _pcm, _e, _f;
    private readonly MemoryBuffer1D<double, Stride1D.Dense> _d;
    private Kernels _k = null!;

    // samples of a channel in the view pcm, how many there were in all, and the steps of the envelope that are done
    private int _have, _steps;
    private long _total, _granule;
    private bool _begun, _started, _finished, _busy;
    private bool _any;   // whether the stream has a packet

    /// <summary>An encoder for <paramref name="channels"/> channels (1 to 255) at <paramref name="sampleRate"/> Hz (8000 to 200000). It compiles no kernels yet (<see cref="WarmUpAsync"/>).</summary>
    public VorbisEncoderGpu(Accelerator accelerator, int sampleRate, int channels, VorbisEncodeOptions? options = null)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        options ??= new VorbisEncodeOptions();
        _accelerator = accelerator;
        _setup = new VorbisEncoderSetup(sampleRate, channels, options);
        var tab = new T(_setup);
        _channels = channels;
        (_short, _long) = (_setup.BlockSizes[0], _setup.BlockSizes[1]);
        _curves = _setup.HoldsBitrate ? 3 : 1;
        IdentificationHeader = _setup.IdentificationPacket();
        CommentHeader = VorbisEncoderSetup.CommentPacket(options.Vendor ?? DefaultVendor, options.Comments);
        SetupHeader = _setup.SetupPacket();

        // how much there is of everything in a segment
        _lines = Math.Max(Math.Min(SegmentValues / channels, MostLines) / (_long / 2) * (_long / 2), Math.Max(2 * _long, 4096));
        int blocks = _lines / (_short / 2) + 1, values = _lines * channels, stride = _lines + 8 * _long, steps = stride / K.Step + 2, partition = _setup.Psys.Max(p => p.NormalP != 0 ? p.NormalPartition : 16);
        _capacity = stride - 3 * _long;                                         // the rest is for what is predicted after the end
        int floats = Math.Max(3 * Math.Max(_long, tab.MaxOctaveLines), 3 * channels * partition), ints = Math.Max(K.FitScratch, channels * (partition + 1) + partition);
        _slots = Math.Clamp(ScratchFloats / floats, 16, MostThreads);
        // a packet at a lowest bitrate may be filled up to more than the encoder would ever write
        int words = 1;
        for (int w = 0; w < 2; w++)
        {
            int half = _setup.BlockSizes[w] / 2, least = tab.Ints[T.BitsPerShortMin] * (w == 0 ? 1 : tab.Ints[T.ShortPerLong]);
            words = Math.Max(words, (Math.Max(tab.PacketWords[w], least / 32 + 2) + half - 1) / half);
        }

        var it = _ints = tab.Ints;
        (it[T.PcmStride], it[T.StepStride], it[T.Lines], it[T.MaxBlocks], it[T.FScratchStride], it[T.QScratchStride], it[T.QWordsPerLine]) = (stride, steps, _lines, blocks, floats, ints, words);
        long at = 0;
        int Next(long size)
        {
            long from = at;
            at += size;
            return checked((int)from);
        }

        Next((K.FMask + _curves) * (long)values);
        it[T.FAmp] = Next(blocks * channels);
        it[T.FPeak] = Next(2 + blocks);
        it[T.FScratch] = Next((long)_slots * floats);
        long allF = at;

        at = 0;
        Next(values);
        it[T.QPosts] = Next((long)blocks * channels * _curves * K.PostStride);
        it[T.QFloor] = Next((long)blocks * channels * K.PostStride);
        it[T.QNonzero] = Next(blocks * channels);
        it[T.QClass] = Next(values);
        it[T.QSize] = Next(blocks * K.Variants);
        it[T.QBits] = Next((long)_lines * words + 1);
        it[T.QScratch] = Next((long)_slots * ints);
        long allQ = at;

        at = 0;
        it[T.EAmp] = Next((long)(steps + K.StepsBefore) * T.EnvelopeBands * channels);
        it[T.EDecay] = Next(steps * channels);
        it[T.EEnergy] = Next((long)steps * channels * T.EnergyLines);
        Next(channels * K.NearDcFloats);                                        // directly before the working memory
        it[T.EScratch] = Next(_slots * 256);
        long allE = at;

        at = 0;
        Next(K.StateInts);
        it[T.BMarks] = Next(steps + 4);
        it[T.BTriggers] = Next(steps + 4);
        it[T.BRecords] = Next(blocks * K.RecordInts);
        long allB = at;

        _it = accelerator.Allocate1D<int>(it.Length);
        _ft = accelerator.Allocate1D<float>(tab.Floats.Length);
        _it.View.CopyFromCPU(it);
        _ft.View.CopyFromCPU(tab.Floats);
        _pcm = accelerator.Allocate1D<float>((long)stride * channels);
        _e = accelerator.Allocate1D<float>(allE);
        _f = accelerator.Allocate1D<float>(allF);
        _b = accelerator.Allocate1D<int>(allB);
        _q = accelerator.Allocate1D<int>(allQ);
        _d = accelerator.Allocate1D<double>(66 * channels);
        _packets = accelerator.Allocate1D<int>((long)_lines * words + 1);
    }

    /// <summary>What the comment header says made the packets, unless <see cref="VorbisEncodeOptions.Vendor"/> does.</summary>
    public const string DefaultVendor = "SpawnDev.Codecs (libvorbis 1.3.7)";

    /// <summary>The first header packet: channels, sample rate, bitrates, block sizes.</summary>
    public byte[] IdentificationHeader { get; }

    /// <summary>The second header packet: the comments.</summary>
    public byte[] CommentHeader { get; }

    /// <summary>The third header packet: codebooks, floors, residues, mappings, modes.</summary>
    public byte[] SetupHeader { get; }

    /// <summary>Samples per second.</summary>
    public int SampleRate => _setup.SampleRate;

    /// <summary>Channels, in the order of Vorbis (5.1: front left, centre, front right, rear left, rear right, low frequencies).</summary>
    public int Channels => _channels;

    /// <summary>The bitrate that the setup expects for this kind of sound, in bits per second; 0 if it does not say.</summary>
    public int NominalBitrate => Math.Max(0, _setup.BitrateNominal);

    /// <summary>For tests: the views b, f and q with what the kernels have left of the segment whose packets come now, and the table that says where it is.</summary>
    internal (ArrayView<int> Blocks, ArrayView<float> Floats, ArrayView<int> Ints, int[] Table) Stages => (_b.View, _f.View, _q.View, _ints);

    // The kernels of an accelerator, for every encoder on it: its kernel cache holds them only weakly
    private sealed class Kernels
    {
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<double>, int, int, int, int, int> Extend = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int> Take = null!, Move = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int> EnvelopeSpectrum = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, int, int> NearDc = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int> EnvelopeBands = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<int>, int> Triggers = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, int, int, int> Cut = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>, int> Transform = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>> Peaks = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, int> Noise = null!, Tone = null!, Mix = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int> Fit = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int> Posts = null!, Write = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int> Quantize = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int> Classify = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>> Place = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>> Gather = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<int>>? Choose;

        public static async Task<Kernels> LoadAsync(Accelerator a)
        {
            var k = new Kernels();
            await KernelLoadBatch.TogetherAsync(a,
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) k.Extend = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<double>, int, int, int, int, int>(K.ExtendKernel); },
                async () => k.Take = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int>(K.TakeKernel),
                async () => k.Move = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int>(K.MoveKernel),
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) k.EnvelopeSpectrum = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<float>, int, int>(K.EnvelopeSpectrumKernel); },
                async () => k.NearDc = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, int, int>(K.NearDcKernel),
                async () => k.EnvelopeBands = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, int, int>(K.EnvelopeBandsKernel),
                async () => k.Triggers = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<float>, ArrayView<int>, int>(K.TriggersKernel),
                async () => k.Cut = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int, int>(K.CutKernel),
                async () => k.Transform = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<float>, int>(K.TransformKernel),
                async () => k.Peaks = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>>(K.PeaksKernel),
                async () => k.Noise = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, int>(K.NoiseKernel),
                async () => k.Tone = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, int>(K.ToneKernel),
                async () => k.Mix = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, int>(K.MixKernel),
                async () => { using (F64EmulationScope.Use(F64EmulationMode.Ieee)) k.Fit = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int>(K.FitKernel); },
                async () => k.Posts = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(K.PostsKernel),
                async () => k.Quantize = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<float>, ArrayView<int>, int, int>(K.QuantizeKernel),
                async () => k.Classify = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<int>, int>(K.ClassifyKernel),
                async () => k.Write = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(K.WriteKernel),
                async () => k.Place = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>>(K.PlaceKernel),
                async () => k.Gather = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<int>, ArrayView<int>>(K.GatherKernel));
            return k;
        }

        // only a held bitrate needs it
        public Task LoadChooseAsync(Accelerator a) => Choose != null ? Task.CompletedTask : KernelLoadBatch.RunAsync(a, async () =>
        {
            using (F64EmulationScope.Use(F64EmulationMode.Ieee))
                Choose = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<float>, ArrayView<int>, ArrayView<int>>(K.ChooseKernel);
        });
    }

    private static readonly ConditionalWeakTable<Accelerator, Task<Kernels>> s_kernels = new();

    private async Task EnsureKernelsAsync()
    {
        if (_k == null)
        {
            Task<Kernels>? load;
            lock (s_kernels)
                if (!s_kernels.TryGetValue(_accelerator, out load) || load.IsFaulted || load.IsCanceled)
                {
                    load = Kernels.LoadAsync(_accelerator);
                    s_kernels.AddOrUpdate(_accelerator, load);
                }
            _k = await load;
        }
        if (_setup.HoldsBitrate) await _k.LoadChooseAsync(_accelerator);
    }

    /// <summary>Compiles and loads every kernel, so that the first sound does not wait for them; in a browser that can take a long time the first time.</summary>
    public async Task WarmUpAsync()
    {
        using var kernelLoads = KernelLoadBatch.Scope(_accelerator);
        await EnsureKernelsAsync();
        using var once = new VorbisEncoderGpu(_accelerator, 44100, 2, _setup.HoldsBitrate ? new VorbisEncodeOptions { Bitrate = 128000 } : null);
        using var silence = _accelerator.Allocate1D<float>(2 * 5000);
        silence.MemSetToZero();
        await once.EncodeAsync(silence.View);
        await once.FinishAsync();
    }

    /// <summary>Forgets the sound: the next samples begin a new one, with the same headers.</summary>
    public void Reset()
    {
        if (_busy) throw new InvalidOperationException("The encoder is at work: wait for the last call first.");
        _begun = _started = _finished = _any = false;
        _total = _granule = 0;
        _have = _steps = 0;
    }

    /// <summary>Takes interleaved samples (full scale -1 to 1), on the accelerator, and returns the packets that are ready. The samples are copied: the view is free again afterwards.</summary>
    public async Task<IReadOnlyList<EncodedVorbisPacket>> EncodeAsync(ArrayView1D<float, Stride1D.Dense> samples)
    {
        var packets = new List<EncodedVorbisPacket>();
        await RunAsync(samples, false, packets.Add);
        return packets;
    }

    /// <summary>The sound is over: returns the packets that are left. <see cref="Reset"/> makes the encoder ready for another one.</summary>
    public async Task<IReadOnlyList<EncodedVorbisPacket>> FinishAsync()
    {
        var packets = new List<EncodedVorbisPacket>();
        await RunAsync(default, true, packets.Add);
        return packets;
    }

    internal async Task RunAsync(ArrayView1D<float, Stride1D.Dense> samples, bool complete, Action<EncodedVorbisPacket> packet)
    {
        if (_busy) throw new InvalidOperationException("The encoder is at work: wait for the last call first.");
        if (_finished) throw new InvalidOperationException("The sound is over: Reset begins a new one.");
        long given = samples.IsValid ? samples.Length : 0;
        if (given % _channels != 0) throw new ArgumentException("The sample count is not a multiple of the channel count.", nameof(samples));
        given /= _channels;
        _busy = true;
        try
        {
            await EnsureKernelsAsync();
            await SegmentsAsync(samples, given, complete, packet);
            _finished = complete;
        }
        finally { _busy = false; }
    }

    private async Task SegmentsAsync(ArrayView1D<float, Stride1D.Dense> samples, long given, bool complete, Action<EncodedVorbisPacket> packet)
    {
        ArrayView<int> it = _it.View, b = _b.View;
        ArrayView<float> pcm = _pcm.View;
        var pacer = new LaunchPacer(_accelerator);
        int enough = (_long / K.Piece + 1) * K.Piece;                           // pieces that are more than a long block: what the sound before the start is predicted from
        if (!_begun)
        {
            _begun = true;
            _pcm.MemSetToZero();
            _have = _long / 2;
        }

        long taken = 0;
        bool starved = false, over = false;
        while (true)
        {
            // more samples
            int take = (int)Math.Min(given - taken, _capacity - _have);
            for (int at = 0; at < take; )
            {
                int count = Math.Min(take - at, Math.Max(1, SegmentValues / _channels));
                _k.Take(count * _channels, it, samples, pcm, checked((int)((taken + at) * _channels)), _have + at);
                await pacer.LaunchedAsync();
                at += count;
            }
            taken += take;
            _have += take;
            _total += take;
            bool all = complete && taken == given;
            if (!_started)
            {
                if (_total < enough && !all) return;
                int count = (int)Math.Min(_total, enough);
                if (count > 2 * 16)
                {
                    _k.Extend(_channels, it, pcm, _d.View, _long / 2 + count - 1, -1, count, _long / 2, 16);
                    await pacer.LaunchedAsync();
                }
                Begin(_long / 2 + count);
                _started = true;
            }

            int end = 0;
            if (all && !over && (starved || _total <= _long))
            {
                // vorbis_analysis_wrote with 0 samples: the sound goes on for three long blocks. It is long enough to predict them: at least the half block before its start is there.
                over = true;
                end = _have;
                int count = Math.Min(end, _long);
                _k.Extend(_channels, it, pcm, _d.View, end - count, 1, count, 3 * _long, 32);
                await pacer.LaunchedAsync();
                _have += 3 * _long;
            }
            int why = await SegmentAsync(pacer, all, end, packet);
            if (why == K.Finished) return;
            starved = why == K.Starved && taken == given;
            if (starved && !complete) return;
            if (starved && over) throw new InvalidOperationException("The cut into blocks does not reach the end of the sound.");
        }
    }

    // The state of vorbis_analysis_init, with `arrived` samples to begin with
    private void Begin(int arrived)
    {
        _e.MemSetToZero();
        var state = new int[_ints[T.BRecords]];
        state[K.SCursor] = _long / 2;
        state[K.SArrived] = arrived;
        state[K.SAvgReservoir] = _ints[T.DesiredFill];
        state[K.SLimitReservoir] = _ints[T.DesiredFill];
        state[K.SAverage] = BitConverter.SingleToInt32Bits(K.MiddleVariant);
        _b.View.SubView(0, state.Length).CopyFromCPU(state);
        _f.View.SubView(_ints[T.FPeak], 2).CopyFromCPU(new[] { -9999f, -9999f });
        _steps = 0;
        _granule = 0;
    }

    // Launches `threads` threads, no more than have working memory at a time
    private static async Task Each(LaunchPacer pacer, int threads, int most, Action<int, int> launch)
    {
        for (int first = 0; first < threads; first += most)
        {
            launch(Math.Min(most, threads - first), first);
            await pacer.LaunchedAsync();
        }
    }

    // The envelope of what is new, the blocks that it allows, and their packets. Returns why there are no more.
    private async Task<int> SegmentAsync(LaunchPacer pacer, bool complete, int end, Action<EncodedVorbisPacket> packet)
    {
        ArrayView<int> it = _it.View, b = _b.View, q = _q.View;
        ArrayView<float> ft = _ft.View, pcm = _pcm.View, e = _e.View, f = _f.View;
        var k = _k;
        int until = Math.Max(_steps, _have / K.Step - 4);
        if (until > _steps)
        {
            int start = _steps, count = until - start;
            await Each(pacer, count * _channels, _slots, (n, first) => k.EnvelopeSpectrum(n, it, ft, pcm, e, first, start));
            k.NearDc(_channels, it, e, start, until);
            await pacer.LaunchedAsync();
            await Each(pacer, count * _channels, 1 << 16, (n, first) => k.EnvelopeBands(n, it, ft, e, first, start));
            k.Triggers(count, it, ft, e, b, start);
            await pacer.LaunchedAsync();
            _steps = until;
        }
        k.Cut(1, it, b, _have, complete ? 1 : 0, end);
        await pacer.LaunchedAsync();
        var state = await _b.View.SubView(0, K.StateInts).CopyToHostAsync();
        int blocks = state[K.SBlocks], drop = state[K.SDrop];
        if (blocks > 0) await PacketsAsync(pacer, blocks, packet);
        if (drop > 0)
        {
            k.Move(_channels, it, pcm, e, drop, _have - drop);
            await pacer.LaunchedAsync();
            _have -= drop;
            _steps -= drop / K.Step;
        }
        return state[K.SEnd];
    }

    private async Task PacketsAsync(LaunchPacer pacer, int blocks, Action<EncodedVorbisPacket> packet)
    {
        ArrayView<int> it = _it.View, b = _b.View, q = _q.View;
        ArrayView<float> ft = _ft.View, pcm = _pcm.View, f = _f.View;
        var k = _k;
        int parts = blocks * _channels;
        await Each(pacer, parts, _slots, (n, first) => k.Transform(n, it, ft, b, pcm, f, first));
        k.Peaks(1, it, ft, b, f);
        await pacer.LaunchedAsync();
        await Each(pacer, parts, _slots, (n, first) => k.Noise(n, it, ft, b, f, first));
        await Each(pacer, parts, _slots, (n, first) => k.Tone(n, it, ft, b, f, first));
        await Each(pacer, parts * _curves, _slots, (n, first) => k.Mix(n, it, ft, b, f, first));
        await Each(pacer, parts * _curves, _slots, (n, first) => k.Fit(n, it, ft, b, f, q, first));
        if (_setup.HoldsBitrate)
        {
            // how large every variant is; then the one that is taken once more
            for (int v = 0; v < K.Variants; v++) await VariantAsync(v);
            k.Choose!(1, it, ft, b, q);
            await pacer.LaunchedAsync();
            await VariantAsync(-1);
        }
        else await VariantAsync(K.MiddleVariant);
        k.Place(1, it, b, q);
        await pacer.LaunchedAsync();
        await Each(pacer, blocks, MostThreads * 16, (n, first) => k.Gather(n, it, b, q, _packets.View));

        int records = _ints[T.BRecords];
        var made = await _b.View.SubView(0, records + blocks * K.RecordInts).CopyToHostAsync();
        var words = await _packets.View.SubView(0, Math.Max(1, made[K.SWords])).CopyToHostAsync();
        for (int i = 0; i < blocks; i++)
        {
            int record = records + i * K.RecordInts;
            var data = new byte[made[record + K.RBytes]];
            Buffer.BlockCopy(words, made[record + K.RWord] * 4, data, 0, data.Length);
            int flags = made[record + K.RFlags];
            int duration = _any ? ((flags & 1) != 0 ? _long : _short) + ((flags & 2) != 0 ? _long : _short) >> 2 : 0;
            _any = true;
            packet(new EncodedVorbisPacket(data, _granule, (flags & 32) != 0) { Duration = duration });
            _granule += made[record + K.RAdvance];
        }

        async Task VariantAsync(int variant)
        {
            await Each(pacer, parts, _slots, (n, first) => k.Posts(n, it, b, q, first, variant));
            await Each(pacer, blocks, _slots, (n, first) => k.Quantize(n, it, ft, b, f, q, first, variant));
            await Each(pacer, blocks, _slots, (n, first) => k.Classify(n, it, ft, b, q, first));
            await Each(pacer, blocks, _slots, (n, first) => k.Write(n, it, b, q, first, variant));
        }
    }

    /// <summary>Frees the buffers on the accelerator. The kernels stay for other encoders on it.</summary>
    public void Dispose()
    {
        _it.Dispose();
        _ft.Dispose();
        _pcm.Dispose();
        _e.Dispose();
        _f.Dispose();
        _b.Dispose();
        _q.Dispose();
        _d.Dispose();
        _packets.Dispose();
    }
}

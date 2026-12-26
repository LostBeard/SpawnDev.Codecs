// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The encoder's stages over a run of frames: all of a file's, or those that a stream (Mp3EncoderStream) has in work.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using K = SpawnDev.Codecs.Audio.Mp3.Mp3EncodeKernels;

namespace SpawnDev.Codecs.Audio.Mp3;

public sealed partial class Mp3EncoderGpu
{
    /// <summary>What the settings of an encode come to.</summary>
    internal sealed class Plan
    {
        public Mp3EncodeOptions Options = null!;
        public int Channels, SampleRate, Version, RateIndex, GranulesPerFrame, FrameSamples;
        public bool Lsf, Vbr, Free, Intensity;
        /// <summary>Bytes of the side info; <see cref="SideBytes"/> with those of the CRC, if the frames have one.</summary>
        public int InfoSide, SideBytes;
        /// <summary>The bits of <see cref="K.HCrc"/> and the others.</summary>
        public int Header;
        public int Coeff, FirstBitrate, BitrateIndex, InfoIndex, InfoBytes;
        /// <summary>A constant bit rate's bytes a frame are Num / SampleRate.</summary>
        public long Num;
        /// <summary>How far main data may reach back, in bytes (0: no reservoir).</summary>
        public int MaxBack;

        /// <summary>Where a frame of a constant bit rate starts, counted from the first.</summary>
        public long Offset(long frame) => frame * Num / SampleRate;

        /// <summary>Frames of a sound: enough that its last sample comes out of a decoder (<see cref="CodecDelay"/> samples later).</summary>
        public long Frames(long samples) => (samples + CodecDelay + FrameSamples - 1) / FrameSamples;
    }

    private static Plan MakePlan(int channels, int sampleRate, Mp3EncodeOptions? options)
    {
        if (channels is < 1 or > 2) throw new NotSupportedException("MP3 carries 1 or 2 channels.");
        var o = options ?? new Mp3EncodeOptions();
        var (version, rateIndex, lsf) = RateInfo(sampleRate);
        bool vbr = o.VbrQuality is not null || o.AverageKbps is not null;
        if (o.VbrQuality is not null && o.AverageKbps is not null) throw new ArgumentException("Either VbrQuality or AverageKbps.", nameof(options));
        if (o.AverageKbps is { } average && (average < 8 || average > (lsf ? 160 : 320))) throw new ArgumentOutOfRangeException(nameof(options), $"AverageKbps is 8..{(lsf ? 160 : 320)} at {sampleRate} Hz.");
        if (o.VbrQuality is < 0 or > 9) throw new ArgumentOutOfRangeException(nameof(options), "VbrQuality is 0..9.");
        if (!Enum.IsDefined(o.ChannelMode)) throw new ArgumentOutOfRangeException(nameof(options), "No such channel mode.");
        if (o.IntensityStereoFrom is < 0 || o is { IntensityStereoFrom: not null, MidSide: false }) throw new ArgumentException("IntensityStereoFrom is a frequency, for joint stereo.", nameof(options));
        if (!Enum.IsDefined(o.Emphasis)) throw new ArgumentOutOfRangeException(nameof(options), "No such emphasis.");
        int brBase = lsf ? 16 : 0;
        bool free = !vbr && o.FreeFormat;   // bit rate index 0
        int bitrateIndex = vbr || free ? 0 : Array.IndexOf(Mp3Tables.BitratesKbps, o.BitrateKbps, brBase, 15) - brBase;
        if (!vbr && !free && bitrateIndex < 1) throw new ArgumentOutOfRangeException(nameof(options), $"{o.BitrateKbps} kbps is not a Layer III bit rate at {sampleRate} Hz.");
        int granulesPerFrame = lsf ? 1 : 2;
        int infoSide = lsf ? (channels == 1 ? 9 : 17) : (channels == 1 ? 17 : 32);
        int sideBytes = infoSide + (o.Crc ? 2 : 0);   // the CRC between header and side info counts as a part of it
        int mode = channels == 1 ? 3 : o.ChannelMode switch { Mp3ChannelMode.Stereo => 0, Mp3ChannelMode.DualChannel => 2, _ => 1 };
        int header = (o.Crc ? K.HCrc : 0) | (o.PrivateBit ? K.HPrivate : 0) | (o.Copyright ? K.HCopyright : 0) | (o.Original ? K.HOriginal : 0)
            | (int)o.Emphasis << K.HEmphasis | mode << K.HMode;
        int coeff = lsf ? 72000 : 144000;
        if (free)
        {
            int frame = (int)((long)coeff * o.BitrateKbps / sampleRate);
            if (o.BitrateKbps is < 8 or > 640 || frame <= 4 + sideBytes || frame > 2300)
                throw new ArgumentOutOfRangeException(nameof(options), $"Free format takes 8 to 640 kbps, with more than {4 + sideBytes} and up to 2300 bytes a frame; {o.BitrateKbps} kbps at {sampleRate} Hz are {frame}.");
        }
        // the Info frame: CBR one unpadded frame of the stream's rate when that holds the tag (header, side info, 156
        // bytes of Xing + LAME-format data), else, and always for VBR, the lowest rate whose frame does
        int infoIndex = bitrateIndex;
        int infoNeed = 4 + infoSide + 156;
        if (!free && (vbr || (long)coeff * Mp3Tables.BitratesKbps[brBase + bitrateIndex] / sampleRate < infoNeed))
            for (infoIndex = 1; infoIndex < 14; infoIndex++)
                if ((long)coeff * Mp3Tables.BitratesKbps[brBase + infoIndex] / sampleRate >= infoNeed) break;
        int infoBytes = !o.WriteInfoFrame ? 0 : (int)((long)coeff * (free ? o.BitrateKbps : Mp3Tables.BitratesKbps[brBase + infoIndex]) / sampleRate);
        if (free && infoBytes < infoNeed) infoBytes = 0;   // all frames of a free format have one size
        long num = (long)coeff * (vbr ? 0 : o.BitrateKbps);   // CBR bytes per frame = num / rate
        // the directions of a granule of short blocks need up to 144 bits (MPEG-1: 108): a frame has to have twice as many
        bool intensity = channels == 2 && o.IntensityStereoFrom is not null && (vbr || (num / sampleRate - 4 - sideBytes) * 8 >= 2 * granulesPerFrame * (lsf ? 168 : 108));
        // main_data_begin's reach in bytes; with constant bit rate every frame is (nearly) as large, and leaves so much of a decoder's buffer
        int maxBack = o.BitReservoir ? (lsf ? 255 : 511) : 0;
        if (!vbr) maxBack = Math.Min(maxBack, Math.Max(0, K.DecoderBytes - (int)((num + sampleRate - 1) / sampleRate)));
        return new Plan
        {
            Options = o, Channels = channels, SampleRate = sampleRate, Version = version, RateIndex = rateIndex, GranulesPerFrame = granulesPerFrame, FrameSamples = 576 * granulesPerFrame,
            Lsf = lsf, Vbr = vbr, Free = free, Intensity = intensity, InfoSide = infoSide, SideBytes = sideBytes, Header = header, Coeff = coeff, FirstBitrate = brBase,
            BitrateIndex = bitrateIndex, InfoIndex = infoIndex, InfoBytes = infoBytes, Num = num, MaxBack = maxBack,
        };
    }

    /// <summary>The kernels that an encode needs (each group compiles on its first use), started together.</summary>
    private Task EnsureKernelsAsync(Plan p, bool stream)
    {
        var o = p.Options;
        var groups = new List<Func<Task>> { EnsureCoreKernelsAsync, p.Lsf ? EnsurePackLsfKernelsAsync : EnsurePackKernelsAsync };
        if (!o.ForceLongBlocks) groups.Add(EnsureSwitchKernelsAsync);
        if (p.Channels == 2) groups.Add(EnsureStereoKernelsAsync);
        if (p.Intensity) groups.Add(EnsureIntensityKernelsAsync);
        if (o.AverageKbps is not null) groups.Add(EnsureAverageKernelsAsync);
        if (p.Vbr) groups.Add(EnsureVbrKernelsAsync);
        else { groups.Add(EnsureCbrKernelsAsync); groups.Add(EnsureQuantizeKernelsAsync); }
        if (p.InfoBytes > 0) groups.Add(EnsureInfoKernelsAsync);
        if (stream) groups.Add(EnsureStreamKernelsAsync);
        return KernelLoadBatch.TogetherAsync(_accelerator, groups.ToArray());
    }

    /// <summary>Granules (of a channel) a launch.</summary>
    private const int UnitChunk = 1024;

    /// <summary>
    /// Working memory for a run of frames, and the stages over them. Frames, granules and units (a granule of a channel) count from the run's first. The first ones of a stream's run
    /// are there for the others' sake: the filters and the choice of block types look back, and main data goes into earlier frames.
    /// </summary>
    internal sealed class FrameWork : IDisposable
    {
        private readonly Mp3EncoderGpu _e;
        private readonly Plan _p;
        private readonly List<IDisposable> _buffers = new();
        private readonly MemoryBuffer1D<float, Stride1D.Dense> _y, _sub, _psyTable, _psyScratch;
        private readonly MemoryBuffer1D<int, Stride1D.Dense> _attacks, _ms, _mainDataBegin;
        private readonly MemoryBuffer1D<byte, Stride1D.Dense> _slots;
        private readonly LaunchPacer _pacer, _quantizers;

        /// <summary>The most frames of a run.</summary>
        public readonly int Capacity;
        public readonly MemoryBuffer1D<int, Stride1D.Dense> Tables, Ix, Side, Work, FrameInfo;
        public readonly MemoryBuffer1D<float, Stride1D.Dense> Xr, Xr34, Xmin;
        /// <summary>Perceptual entropies: constant bit rate only.</summary>
        public readonly MemoryBuffer1D<float, Stride1D.Dense> Entropy;
        public readonly MemoryBuffer1D<long, Stride1D.Dense> FrameOffsets;

        /// <summary>The run: its frames and units, set by <see cref="AnalyzeAsync"/>.</summary>
        public int Frames, Units;
        /// <summary>Units of a frame.</summary>
        public readonly int FrameUnits;

        /// <summary>For the launches between the stages.</summary>
        public LaunchPacer Pacer => _pacer;
        /// <summary>The quantizers' loops are long: each launch a submission of its own.</summary>
        public LaunchPacer Quantizers => _quantizers;

        public FrameWork(Mp3EncoderGpu encoder, Plan plan, int frames)
        {
            (_e, _p, Capacity) = (encoder, plan, frames);
            FrameUnits = plan.GranulesPerFrame * plan.Channels;
            int granules = frames * plan.GranulesPerFrame, units = granules * plan.Channels;
            try
            {
                Tables = New<int>(K.IntConsts);
                Tables.View.CopyFromCPU(IntTables(plan.SampleRate));
                _psyTable = New<float>(K.PsyConsts);
                _psyTable.View.CopyFromCPU(PsyTables(plan.SampleRate));
                _y = New<float>((long)units * 18 * 64);
                _sub = New<float>((long)units * 18 * 32);
                Xr = New<float>((long)units * 576);
                Xr34 = New<float>((long)units * 576);   // |xr| ^ (3/4), once per value for the quantizers
                Ix = New<int>((long)units * 576);
                Side = New<int>((long)units * K.SideInts);
                _slots = New<byte>((long)units * K.SlotBytes);
                _psyScratch = New<float>((long)units * K.ScratchFloats);
                Xmin = New<float>((long)units * K.XStride);
                _attacks = New<int>(granules + 2);
                Work = New<int>((long)units * K.WorkInts + (long)Math.Min(units, UnitChunk) * K.SplitInts);
                FrameOffsets = New<long>(frames + 1);
                FrameInfo = New<int>(Math.Max(1, frames * 2));
                _ms = New<int>(Math.Max(1, frames));
                _mainDataBegin = New<int>(Math.Max(1, frames));
                Entropy = New<float>(plan.Vbr ? 1 : units);
            }
            catch
            {
                Dispose();
                throw;
            }
            _pacer = new LaunchPacer(encoder._accelerator);
            _quantizers = new LaunchPacer(encoder._accelerator, 1, 8);
        }

        private MemoryBuffer1D<T, Stride1D.Dense> New<T>(long length) where T : unmanaged
        {
            var b = _e._accelerator.Allocate1D<T>(length);
            _buffers.Add(b);
            return b;
        }

        public void Dispose()
        {
            foreach (var b in _buffers) b.Dispose();
            _buffers.Clear();
        }

        /// <summary>Launches for the frames [from, to), <see cref="FramesPerLaunch"/> at a time.</summary>
        public async Task LaunchFrames(string kernel, int from, int to, Action<int, int> launch)
        {
            for (int first = from; first < to; first += _e.FramesPerLaunch)
            {
                launch(first, Math.Min(_e.FramesPerLaunch, to - first));
                await _pacer.LaunchedAsync(kernel);
            }
        }

        /// <summary>Launches for the threads [from, to), a quarter of a million at a time.</summary>
        public async Task Launch(string kernel, long from, long to, Action<int, long> launch)
        {
            const int Chunk = 1 << 18;
            for (long first = from; first < to; first += Chunk)
            {
                launch((int)Math.Min(Chunk, to - first), first);
                await _pacer.LaunchedAsync(kernel);
            }
        }

        /// <summary>Launches for the threads [from, to), <see cref="UnitChunk"/> at a time: a granule's or a frame's work each.</summary>
        public async Task LaunchUnits(string kernel, int from, int to, Action<int, int> launch)
        {
            for (int first = from; first < to; first += UnitChunk)
            {
                launch(Math.Min(UnitChunk, to - first), first);
                await _pacer.LaunchedAsync(kernel);
            }
        }

        /// <summary>
        /// Everything before the bits, for a run of <paramref name="frames"/>: filters, block types and transforms, then for those from <paramref name="from"/> on the masks, one or two
        /// channels' form and what the quantizers read. <paramref name="pcm"/> has <paramref name="samples"/> of each channel, from the run's first frame on. <paramref name="beyond"/>: so many
        /// granules after the run have their samples there too, and the block types take their attacks into account (0: the sound ends with the run).
        /// </summary>
        public async Task AnalyzeAsync(ArrayView<float> pcm, long samples, int frames, int from, int beyond)
        {
            var (e, p, o) = (_e, _p, _p.Options);
            int channels = p.Channels, granules = frames * p.GranulesPerFrame, slots = granules * 18;
            (Frames, Units) = (frames, granules * channels);
            int u0 = from * FrameUnits, g0 = from * p.GranulesPerFrame, lsf = p.Lsf ? 1 : 0;
            _ms.MemSetToZero();
            Side.MemSetToZero();
            Entropy.MemSetToZero();   // (the frames before `from` have none)
            await Launch(nameof(_polyphase), 0, (long)channels * slots * 64, (n, f) => e._polyphase(n, pcm, e._consts.View, _y.View, channels, samples, slots, f));
            await Launch(nameof(_matrix), 0, (long)channels * slots * 32, (n, f) => e._matrix(n, _y.View, e._consts.View, _sub.View, f));
            // window switching: attacks per granule, then the block types (side[SBlockType], zero = long when forced)
            if (!o.ForceLongBlocks)
            {
                await Launch(nameof(_attack), 0, granules + beyond, (n, f) => e._attack(n, pcm, _attacks.View, channels, samples, (int)f));
                await Launch(nameof(_blockType), 0, granules, (n, f) => e._blockType(n, _attacks.View, Side.View, granules + beyond, channels, (int)f, o.MixedBlocks && p.SampleRate != 8000 ? 1 : 0));
            }
            await Launch(nameof(_mdct), 0, (long)channels * granules * 32, (n, f) => e._mdct(n, _sub.View, e._consts.View, Xr.View, Side.View, Tables.View, granules, slots, channels, f));
            await Launch(nameof(_alias), (long)u0 * 31 * 8, (long)Units * 31 * 8, (n, f) => e._alias(n, Xr.View, e._consts.View, Side.View, f));

            // masks: CBR and an average bit rate at the model's threshold; VBR scaled by quality, 6 dB below (0) .. 6 dB above (9)
            float maskScale = o.VbrQuality is { } quality ? (float)Math.Pow(10, (-6 + 12.0 * quality / 9) / 10) : 1f;
            await LaunchUnits(nameof(_psy), u0, Units, (n, f) => e._psy(n, Xr.View, Tables.View, Side.View, _psyTable.View, _psyScratch.View, Xmin.View, maskScale, f));
            if (p.Intensity)
            {
                // the first bands that begin at the frequency or above it (a line is rate / 1152 wide, one of a short block three times that); the highest with a scalefactor always has a direction
                var ints = IntTables(p.SampleRate);
                double line = o.IntensityStereoFrom!.Value * 1152.0 / p.SampleRate;
                int fromLong = 0, fromShort = 0;
                while (fromLong < 20 && ints[K.IBounds + fromLong] < line) fromLong++;
                while (fromShort < 11 && ints[K.IShort + fromShort] * 3 < line) fromShort++;
                await LaunchUnits(nameof(_intensity), g0, granules, (n, f) => e._intensity(n, Xr.View, Xmin.View, Side.View, Tables.View, fromLong, fromShort, lsf, f));
            }
            if (channels == 2)
            {
                int mode = o.ChannelMode switch { Mp3ChannelMode.Joint => 1, Mp3ChannelMode.MidSide => 2, _ => 0 };
                await LaunchUnits(nameof(_midSide), from, frames, (n, f) => e._midSide(n, Xr.View, Xmin.View, Side.View, _ms.View, Tables.View, p.GranulesPerFrame, mode, f));
            }
            // |xr| ^ (3/4) once per value (after mid / side, which rewrites xr): the quantizers' loops then need no logarithm
            await Launch(nameof(_threeQuarter), (long)u0 * 576, (long)Units * 576, (n, f) => e._threeQuarter(n, Xr.View, Xr34.View, f));
            if (!p.Vbr) await LaunchUnits(nameof(_pe), u0, Units, (n, f) => e._pe(n, Xr.View, Xmin.View, Tables.View, Side.View, Entropy.View, f));
        }

        /// <summary>
        /// Constant bit rate: where the run's frames lie, their padding, and each granule's share of its own frame's bits. <paramref name="before"/>: frames before the run;
        /// <paramref name="at"/>: where its first goes.
        /// </summary>
        public async Task LayOutAsync(long before, long at)
        {
            _e._layout(Frames + 1, FrameOffsets.View, FrameInfo.View, Side.View, Entropy.View, Frames, _p.Num, _p.SampleRate, _p.BitrateIndex, _p.SideBytes, _p.GranulesPerFrame, _p.Channels, at, before);
            await _pacer.LaunchedAsync(nameof(_layout));
        }

        /// <summary>
        /// A stream's bit reservoir: the budgets of the frames [from, to), planned across frames; the run has the <see cref="K.FramesAhead"/> after them, or ends with the sound.
        /// <paramref name="state"/>: what it carries (<see cref="K.BudgetLongs"/>); <paramref name="before"/>: frames before the run.
        /// </summary>
        public Task BudgetAsync(ArrayView<long> state, long before, int from, int to) => LaunchFrames(nameof(_streamBudget), from, to, (first, count) =>
            _e._streamBudget(1, Side.View, Entropy.View, FrameOffsets.View, state, before, Frames, first, count, _p.GranulesPerFrame, _p.Channels, _p.SideBytes, _p.MaxBack));

        /// <summary>The quantizer with a budget, for the frames [from, to). <paramref name="requantOnly"/> 1: only the granules that ask for it.</summary>
        public async Task QuantizeAsync(int from, int to, int requantOnly)
        {
            int launches = K.QuantizeLaunches(_e.QuantizerIterations), end = to * FrameUnits, lsf = _p.Lsf ? 1 : 0;
            for (int first = from * FrameUnits; first < end; first += UnitChunk)
                for (int launch = 0; launch < launches; launch++)
                {
                    _e._quantize(Math.Min(UnitChunk, end - first), Xr.View, Xr34.View, _e._consts.View, Ix.View, Side.View, Tables.View, Xmin.View, Work.View, lsf, requantOnly, first,
                        launch, _e.QuantizerIterations, Units);
                    // the first of a chunk, those that go on and the last (the split) by their own names: measurements
                    await _quantizers.LaunchedAsync(launch == 0 ? nameof(_quantize) + " first" : launch == launches - 1 ? nameof(_quantize) + " last" : nameof(_quantize));
                }
        }

        /// <summary>The scalefactors' form, after the quantizers.</summary>
        public Task PackAsync(int from, int to)
        {
            var pack = _p.Lsf ? _e._packLsf : _e._pack;
            int threads = _p.Lsf ? FrameUnits : FrameUnits / 2;   // MPEG-1: a frame's two granules together
            return LaunchUnits(nameof(_pack), from * threads, to * threads, (n, f) => pack(n, Ix.View, Side.View, Tables.View, Work.View, _p.Channels, f, _e.PlainScalefactors ? 1 : 0));
        }

        /// <summary>
        /// Write the frames [from, to) into <paramref name="output"/>, which is 0 where they go. <paramref name="state"/> [0] carries from launch to launch, and in a stream from run to run,
        /// where the main data ended; <paramref name="moved"/>: bytes of main data between the start of the run before and this one's.
        /// </summary>
        public async Task WriteAsync(ArrayView<byte> output, ArrayView<long> state, int from, int to, long moved)
        {
            var (e, p) = (_e, _p);
            int lsf = p.Lsf ? 1 : 0;
            await LaunchFrames(nameof(_mainData), from, to, (first, count) => e._mainData(1, Side.View, FrameOffsets.View, _mainDataBegin.View, state, first, count, p.GranulesPerFrame, p.Channels,
                p.SideBytes, p.MaxBack, first == from ? moved : 0));
            await LaunchUnits(nameof(_writeGranule), from * FrameUnits, to * FrameUnits, (n, f) => e._writeGranule(n, Ix.View, Side.View, Tables.View, _slots.View, lsf, f));
            await LaunchUnits(nameof(_writeFrame), from, to, (n, f) => e._writeFrame(n, Side.View, _slots.View, FrameOffsets.View, FrameInfo.View, _mainDataBegin.View, output, _ms.View, p.Channels,
                lsf, p.Version, p.RateIndex, p.SideBytes, f, p.Header));
        }
    }

    /// <summary>
    /// CRC-16 of <paramref name="audio"/> [from, to) into <paramref name="crc"/>, which is 0 before, in bounded launches.
    /// </summary>
    internal async Task AudioCrcAsync(ArrayView<byte> audio, long from, long to, ArrayView<int> crc, LaunchPacer pacer)
    {
        _crcShift ??= _accelerator.Allocate1D(K.CrcShiftTable());
        // whole segments that end where the audio does: the first may begin before it, where 0 counts
        long segments = (to - from + K.CrcSegment - 1) / K.CrcSegment, start = to - segments * K.CrcSegment;
        using var crcs = _accelerator.Allocate1D<int>(Math.Max(1, Math.Min(segments, CrcSegmentsPerLaunch)));
        for (long first = 0; first < segments; first += CrcSegmentsPerLaunch)
        {
            int count = (int)Math.Min(CrcSegmentsPerLaunch, segments - first);
            _musicCrc(count, audio, _crcTable.View, crcs.View, start + first * K.CrcSegment, from);
            await pacer.LaunchedAsync(nameof(_musicCrc));
            _musicCrcJoin(1, crcs.View, _crcShift.View, crc, count);
            await pacer.LaunchedAsync(nameof(_musicCrcJoin));
        }
        await _accelerator.SynchronizeAsync();   // before the segments' buffer goes
    }

    /// <summary>A stream's audio goes on by the first <paramref name="bytes"/> of <paramref name="audio"/>: its CRC in <paramref name="crc"/>. <paramref name="part"/>: one int to work with.</summary>
    internal async Task AppendCrcAsync(ArrayView<byte> audio, long bytes, ArrayView<int> crc, ArrayView<int> part)
    {
        var pacer = new LaunchPacer(_accelerator);
        part.MemSetToZero();
        await AudioCrcAsync(audio, 0, bytes, part, pacer);
        _crcAppend(1, crc, part, _crcShift!.View, _crcTable.View, bytes);
        await pacer.LaunchedAsync(nameof(_crcAppend));
    }

    /// <summary>Copy <paramref name="count"/> bytes between two buffers, from any place to any other.</summary>
    internal async Task MoveBytesAsync(ArrayView<byte> from, ArrayView<byte> to, long start, long at, long count, LaunchPacer pacer)
    {
        const int Chunk = 1 << 20;
        for (long done = 0; done < count; done += Chunk)
        {
            _moveBytes((int)Math.Min(Chunk, count - done), from, to, start + done, at + done);
            await pacer.LaunchedAsync(nameof(_moveBytes));
        }
    }

    /// <summary>
    /// The Info frame (seek table, delay and padding, CRCs) into <paramref name="output"/>'s first bytes. <paramref name="frameOffsets"/>: where a variable bit rate's frames lie (a constant
    /// one's follow from it).
    /// </summary>
    internal async Task InfoFrameAsync(Plan p, ArrayView<byte> output, ArrayView<long> frameOffsets, long frames, long samples, long totalBytes, ArrayView<int> crc)
    {
        var a = _accelerator;
        string encoder = p.Options.InfoEncoder ?? "";
        var name = new byte[9];
        System.Text.Encoding.ASCII.GetBytes(encoder).AsSpan(0, Math.Min(9, encoder.Length)).CopyTo(name);
        using var nameView = a.Allocate1D<byte>(9);
        nameView.View.CopyFromCPU(name);
        // gapless: a decoder drops delay + 529 samples at the start (our latency is CodecDelay) and padding - 529 at the
        // end, so delay + samples + padding covers every frame (the convention LAME's own files follow)
        int delay = CodecDelay - 529;
        int padding = (int)(frames * p.FrameSamples - samples - delay);
        var ip = new long[K.InfoParams];
        ip[K.InfoVersion] = p.Version; ip[K.InfoRate] = p.RateIndex; ip[K.InfoBitrate] = p.InfoIndex; ip[K.InfoChannels] = p.Channels;
        ip[K.InfoSide] = p.InfoSide; ip[K.InfoBytes] = p.InfoBytes; ip[K.InfoFrames] = frames; ip[K.InfoTotal] = totalBytes;
        ip[K.InfoVbr] = p.Vbr ? 1 : 0; ip[K.InfoDelay] = delay; ip[K.InfoPadding] = padding;
        ip[K.InfoNum] = p.Num; ip[K.InfoHz] = p.SampleRate;
        using var ipView = a.Allocate1D<long>(K.InfoParams);
        ipView.View.CopyFromCPU(ip);
        _infoFrame(1, output, frameOffsets, nameView.View, _crcTable.View, crc, ipView.View);
        await a.SynchronizeAsync();
    }
}

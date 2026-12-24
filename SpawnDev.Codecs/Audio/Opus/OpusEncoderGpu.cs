// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Opus encoder on the accelerator (RFC 6716; libopus 1.5.2 opus_encode, fixed point). This is libopus' Opus layer (opus_encode_native + opus_encode_frame_native) as a
// dispatcher around the CELT and SILK encoders. The host makes only the decisions libopus makes from the settings and its own
// earlier decisions: the CBR byte budget, the equivalent rate, the mono / stereo stream decision, the mode, the bandwidth (end
// band), the split of long packets and the TOC byte value. None of these reads a sample. Kernels do all the
// work on the samples and the bytes: the delay-compensation buffer, the DC reject (or VOIP high-pass), the low-rate
// stereo width fade, the frame encode, and the packet assembly (TOC, code 1 / 3 framing, CBR padding).
//
// What only SILK and hybrid frames need is in OpusEncoderGpu.Speech.cs, what the tonality analysis (complexity 10) says
// about the sound in OpusEncoderGpu.Analysis.cs; without the analysis DTX is SILK's alone.
//
// Upstream: libopus src/opus_encoder.c, src/repacketizer.c, silk/biquad_alt.c. BSD 3-Clause, NOTICE.md.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus.Celt;
using SpawnDev.Codecs.Audio.Opus.Silk;
using System.Runtime.CompilerServices;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>Opus encoder application (libopus OPUS_APPLICATION_*). Named apart from Concentus' OpusApplication so code
/// referencing both has no ambiguity.</summary>
public enum OpusEncoderApplication
{
    /// <summary>OPUS_APPLICATION_VOIP: the Opus layer high-passes the input (60 Hz) instead of the 3 Hz DC reject.</summary>
    Voip = 2048,
    /// <summary>OPUS_APPLICATION_AUDIO.</summary>
    Audio = 2049,
    /// <summary>OPUS_APPLICATION_RESTRICTED_LOWDELAY: no 4 ms delay compensation (CELT-only in libopus too).</summary>
    RestrictedLowDelay = 2051,
}

/// <summary>The signal type hint (libopus OPUS_SET_SIGNAL); it moves the bandwidth and mono / stereo thresholds.</summary>
public enum OpusEncoderSignal
{
    /// <summary>OPUS_AUTO.</summary>
    Auto = -1000,
    /// <summary>OPUS_SIGNAL_VOICE.</summary>
    Voice = 3001,
    /// <summary>OPUS_SIGNAL_MUSIC.</summary>
    Music = 3002,
}

/// <summary>
/// Opus encoder whose encode runs on the accelerator. Byte-identical to a fixed-point libopus 1.5.2 encoder at the same settings, complexity
/// 0..10; <see cref="Mode"/> is libopus' OPUS_SET_FORCE_MODE, and CELT-only unless set. One instance per stream (it keeps the inter-frame state on the accelerator). Input is interleaved int16 PCM at
/// <see cref="SampleRateHz"/> with <see cref="ChannelCount"/> channels, 2.5 .. 120 ms per call.
/// </summary>
public sealed partial class OpusEncoderGpu : IDisposable
{
    /// <summary>OPUS_AUTO for <see cref="Bitrate"/>.</summary>
    public const int BitrateAuto = -1000;
    /// <summary>OPUS_BITRATE_MAX for <see cref="Bitrate"/>.</summary>
    public const int BitrateMax = -1;
    /// <summary>The largest packet libopus produces (it caps the output at 1276 bytes per 20 ms frame).</summary>
    public const int MaxPacketBytes = 1276;
    /// <summary>The longest Opus packet (120 ms at 48 kHz) in samples per channel.</summary>
    public const int MaxSamplesPerChannel = 5760;

    private const int ModeSilk = 1000, ModeHybrid = 1001, ModeCelt = 1002;     // libopus MODE_*
    private const int BwNarrow = 1101, BwMedium = 1102, BwWide = 1103, BwSuperWide = 1104, BwFull = 1105;
    private const int MaxFrames = 6;                                           // 120 ms = 6 x 20 ms CELT frames
    private const int VariableHpMinCutoffHz = 60;                              // silk/tuning_parameters.h
    private const int StereoVoiceThreshold = 19000, StereoMusicThreshold = 17000;

    // opus_encoder.c bandwidth transition tables: {threshold, hysteresis} for NB<->MB, MB<->WB, WB<->SWB, SWB<->FB.
    private static readonly int[] MonoVoiceBandwidthThresholds = { 9000, 700, 9000, 700, 13500, 1000, 14000, 2000 };
    private static readonly int[] MonoMusicBandwidthThresholds = { 9000, 700, 9000, 700, 11000, 1000, 12000, 2000 };
    private static readonly int[] StereoVoiceBandwidthThresholds = { 9000, 700, 9000, 700, 13500, 1000, 14000, 2000 };
    private static readonly int[] StereoMusicBandwidthThresholds = { 9000, 700, 9000, 700, 11000, 1000, 12000, 2000 };

    private readonly Accelerator _accelerator;
    private readonly int _encoderBuffer;                                       // st->encoder_buffer (10 ms)
    private readonly int _delayCompensation;                                   // st->delay_compensation (4 ms)
    private readonly MemoryBuffer1D<short, Stride1D.Dense> _delay;             // st->delay_buffer
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _hpMem;               // st->hp_mem
    private readonly MemoryBuffer1D<short, Stride1D.Dense> _pcmBuf;            // pcm_buf (delay + a frame of up to 60 ms), then the 2.5 ms before a change of modes
    private readonly MemoryBuffer1D<short, Stride1D.Dense> _window;            // the CELT window, Q15
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _frameLengths;        // CELT bytes per frame of the packet
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _packetLength;        // the assembled packet's length
    private readonly StageBuffer<short> _dInput;
    private readonly StageBuffer<byte> _frames;                                // one slot of curr_max bytes per frame
    private readonly StageBuffer<byte> _packet;

    private Action<Index1D, ArrayView<short>, ArrayView<short>, int, int> _delayHeadKernel = null!;
    private Action<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, int> _dcRejectKernel = null!;
    private Action<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, HpBiquad> _hpCutoffKernel = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int> _delayUpdateKernel = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int> _stereoFadeKernel = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, PacketForm> _assembleKernel = null!;

    // The CELT encoder (CeltEncoderGpu: celt_encode_with_ec, one thread per call) and its persistent state.
    private readonly CeltModeGpu _celtMode;
    private readonly IDisposable _celtModeBuffer;
    private readonly MemoryBuffer1D<uint, Stride1D.Dense> _pvqU;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _celtState;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _celtWork;
    private readonly MemoryBuffer1D<int, Stride1D.Dense> _celtCtl;
    private readonly int[] _celtCtlHost = new int[(int)CeltEncoderGpu.Ctl.Count];
    // celt_encode_with_ec as four stage kernels (analysis, coding decisions + energies, bands, finish): each stays small
    // enough for the browser backends' shader compilers, and every backend runs the same path.
    private Action<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>[] _celtStageKernels = null!;
    private Action<Index1D, ArrayView<int>> _celtResetKernel = null!;
    // Kernels load lazily (EnsureKernelsAsync, awaited by the encode path): the constructor compiles nothing. The CELT
    // state reset (constructor, Reset) runs before the next frame is coded, once the reset kernel is loaded.
    private Task? _kernelsLoad;
    private bool _celtResetPending = true;

    // libopus OpusEncoder state the dispatch keeps (st->...).
    private int _streamChannels;
    private int _mode = ModeHybrid;                                            // opus_encoder_init sets MODE_HYBRID
    private int _bandwidth = BwFull, _autoBandwidth;
    private bool _first = true;
    private int _hybridStereoWidthQ14 = 1 << 14;
    // The CELT encoder's CTL state that the Opus layer sets and leaves (it persists between calls, as in libopus).
    private int _celtConstrainedVbr = 1, _celtEnd = 21, _celtPred = 2, _celtSignal, _celtOffset;
    private bool _celtMask;

    /// <summary>An encoder for <paramref name="channelCount"/> channels at <paramref name="sampleRateHz"/> (8000, 12000,
    /// 16000, 24000 or 48000).</summary>
    public OpusEncoderGpu(Accelerator accelerator, int sampleRateHz, int channelCount, OpusEncoderApplication application)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        if (sampleRateHz != 8000 && sampleRateHz != 12000 && sampleRateHz != 16000 && sampleRateHz != 24000 && sampleRateHz != 48000)
            throw new ArgumentOutOfRangeException(nameof(sampleRateHz), "Opus encodes 8, 12, 16, 24 or 48 kHz.");
        if (channelCount != 1 && channelCount != 2) throw new ArgumentOutOfRangeException(nameof(channelCount));
        if (application != OpusEncoderApplication.Voip && application != OpusEncoderApplication.Audio && application != OpusEncoderApplication.RestrictedLowDelay)
            throw new ArgumentOutOfRangeException(nameof(application));
        _accelerator = accelerator;
        SampleRateHz = sampleRateHz;
        ChannelCount = channelCount;
        Application = application;
        _streamChannels = channelCount;
        _encoderBuffer = sampleRateHz / 100;
        _delayCompensation = sampleRateHz / 250;

        _delay = accelerator.Allocate1D<short>((long)_encoderBuffer * channelCount);
        _delay.MemSetToZero();
        _hpMem = accelerator.Allocate1D<int>(4);
        _hpMem.MemSetToZero();
        _pcmBuf = accelerator.Allocate1D<short>(TailAt + (long)sampleRateHz / 400 * channelCount);
        _window = accelerator.Allocate1D(CeltModeTables.Window.Select(w => (short)w).ToArray());
        _frameLengths = accelerator.Allocate1D<int>(MaxFrames + 1);                 // and one for frames that are not in the packet
        _packetLength = accelerator.Allocate1D<int>(1);
        _dInput = new StageBuffer<short>(accelerator);
        _frames = new StageBuffer<byte>(accelerator);
        _packet = new StageBuffer<byte>(accelerator);

        (_celtMode, _celtModeBuffer) = CeltModeGpu.Upload(accelerator);
        _pvqU = accelerator.Allocate1D(CeltPvqTables.Data);
        _celtState = accelerator.Allocate1D<int>(CeltEncoderGpu.StateInts);
        _celtWork = accelerator.Allocate1D<int>(CeltEncoderGpu.WorkInts);
        _celtCtl = accelerator.Allocate1D<int>((int)CeltEncoderGpu.Ctl.Count);
    }

    /// <summary>
    /// The encoder's kernels, loaded once per accelerator and shared by every encoder on it. <see cref="OggOpusEncoder"/>
    /// makes an encoder per call, and the accelerator's kernel cache holds compiled kernels only weakly: launchers owned by
    /// short-lived encoders would be collected and every later encode would compile them again. Held here they live as
    /// long as the accelerator.
    /// </summary>
    private sealed class SharedKernels
    {
        public Action<Index1D, ArrayView<short>, ArrayView<short>, int, int> DelayHead = null!;
        public Action<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, int> DcReject = null!;
        public Action<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, HpBiquad> HpCutoff = null!;
        public Action<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int> DelayUpdate = null!;
        public Action<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int> StereoFade = null!;
        public Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, PacketForm> Assemble = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>[] CeltStages = null!;
        public Action<Index1D, ArrayView<int>> CeltReset = null!;
        public Action<Index1D, ArrayView<float>, ArrayView<short>> FloatToS16 = null!;

        /// <summary>Load every kernel (awaited loads: each compile yields to the browser's event loop first).</summary>
        public static async Task<SharedKernels> LoadAsync(Accelerator a)
        {
            var k = new SharedKernels();
            k.DelayHead = await KernelLoadTrace.Timed("DelayHeadKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, int, int>(DelayHeadKernel));
            k.DcReject = await KernelLoadTrace.Timed("DcRejectKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, int>(DcRejectKernel));
            k.HpCutoff = await KernelLoadTrace.Timed("HpCutoffKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, int, ArrayView<short>, int, ArrayView<int>, int, int, HpBiquad>(HpCutoffKernel));
            k.DelayUpdate = await KernelLoadTrace.Timed("DelayUpdateKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int>(DelayUpdateKernel));
            k.StereoFade = await KernelLoadTrace.Timed("StereoFadeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, int, int, int, int>(StereoFadeKernel));
            k.Assemble = await KernelLoadTrace.Timed("AssembleKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, PacketForm>(AssembleKernel));
            k.CeltStages = new[]
            {
                await KernelLoadTrace.Timed("AnalysisKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>(CeltEncoderGpu.AnalysisKernel)),
                await KernelLoadTrace.Timed("CodingKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>(CeltEncoderGpu.CodingKernel)),
                await KernelLoadTrace.Timed("BandsKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>(CeltEncoderGpu.BandsKernel)),
                await KernelLoadTrace.Timed("FinishKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, CeltModeGpu, ArrayView<uint>>(CeltEncoderGpu.FinishKernel)),
            };
            k.CeltReset = await KernelLoadTrace.Timed("ResetKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>>(CeltEncoderGpu.ResetKernel));
            k.FloatToS16 = await KernelLoadTrace.Timed("FloatToS16Kernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<float>, ArrayView<short>>(PcmConvertKernels.FloatToS16Kernel));
            return k;
        }
    }

    private static readonly ConditionalWeakTable<Accelerator, Task<SharedKernels>> s_sharedKernels = new();

    private static Task<SharedKernels> GetSharedKernelsAsync(Accelerator accelerator)
    {
        lock (s_sharedKernels)
        {
            if (s_sharedKernels.TryGetValue(accelerator, out var load) && !load.IsFaulted && !load.IsCanceled) return load;
            load = SharedKernels.LoadAsync(accelerator);
            s_sharedKernels.AddOrUpdate(accelerator, load);
            return load;
        }
    }

    /// <summary>The float -> int16 conversion kernel (<see cref="PcmConvertKernels.FloatToS16Kernel"/>) of <paramref name="accelerator"/>'s shared set.</summary>
    internal static async Task<Action<Index1D, ArrayView<float>, ArrayView<short>>> GetFloatToS16Async(Accelerator accelerator)
        => (await GetSharedKernelsAsync(accelerator)).FloatToS16;

    /// <summary>Load every kernel once (the accelerator's shared set; see <see cref="SharedKernels"/>).</summary>
    private Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var k = await GetSharedKernelsAsync(_accelerator);
        _delayHeadKernel = k.DelayHead;
        _dcRejectKernel = k.DcReject;
        _hpCutoffKernel = k.HpCutoff;
        _delayUpdateKernel = k.DelayUpdate;
        _stereoFadeKernel = k.StereoFade;
        _assembleKernel = k.Assemble;
        _celtStageKernels = k.CeltStages;
        _celtResetKernel = k.CeltReset;
    }

    /// <summary>Input sample rate in Hz.</summary>
    public int SampleRateHz { get; }

    /// <summary>Input channels.</summary>
    public int ChannelCount { get; }

    /// <summary>The application the encoder was created for.</summary>
    public OpusEncoderApplication Application { get; }

    /// <summary>Bits per second (OPUS_SET_BITRATE): 500..300000 for each channel, as libopus limits it (a variable rate goes no
    /// higher than 260000),
    /// <see cref="BitrateAuto"/> (the default) or <see cref="BitrateMax"/>.</summary>
    public int Bitrate
    {
        get => _userBitrate;
        set
        {
            if (value != BitrateAuto && value != BitrateMax && value <= 0) throw new ArgumentOutOfRangeException(nameof(value));
            _userBitrate = value == BitrateAuto || value == BitrateMax ? value : Math.Clamp(value, 500, 300000 * ChannelCount);
        }
    }
    private int _userBitrate = BitrateAuto;

    /// <summary>The encoder's lookahead in samples per channel at <see cref="SampleRateHz"/> (OPUS_GET_LOOKAHEAD: 2.5 ms,
    /// plus the 4 ms delay compensation unless restricted low delay); an Ogg Opus pre-skip is this at 48 kHz.</summary>
    public int Lookahead => SampleRateHz / 400 + (Application == OpusEncoderApplication.RestrictedLowDelay ? 0 : _delayCompensation);

    /// <summary>Variable bitrate (OPUS_SET_VBR); libopus' default is on.</summary>
    public bool Vbr { get; set; } = true;

    /// <summary>Constrained VBR (OPUS_SET_VBR_CONSTRAINT); libopus' default is on.</summary>
    public bool VbrConstraint { get; set; } = true;

    /// <summary>Complexity 0..10 (OPUS_SET_COMPLEXITY; libopus' default 9). At 10, for input of 16 kHz and more, every packet is analysed first: whether it is speech or music, and
    /// how much bandwidth it has. The encoder then waits for the accelerator once a packet.</summary>
    public int Complexity
    {
        get => _complexity;
        set => _complexity = value is >= 0 and <= 10 ? value : throw new ArgumentOutOfRangeException(nameof(value), "0..10");
    }
    private int _complexity = 9;

    /// <summary>
    /// How much of the input a packet holds, in milliseconds (2.5, 5, 10, 20, 40, 60, 80, 100 or 120; OPUS_SET_EXPERT_FRAME_DURATION), or null for all of it (the default). With a number
    /// the input can be longer: at complexity 10 the encoder hears up to 1.9 s of it before it decides, and the next call starts right behind the packet's samples.
    /// </summary>
    public double? PacketDurationMs
    {
        get => _packetDurationMs;
        set => _packetDurationMs = value is null or 2.5 or 5 or 10 or 20 or 40 or 60 or 80 or 100 or 120 ? value
            : throw new ArgumentOutOfRangeException(nameof(value), "2.5, 5, 10, 20, 40, 60, 80, 100 or 120.");
    }
    private double? _packetDurationMs;

    // frame_size_select: what is coded of so many samples per channel
    internal int PacketSamples(int given)
    {
        if (_packetDurationMs is not { } ms) return given;
        int samples = (int)(SampleRateHz * ms / 1000);
        return samples <= given ? samples : throw new ArgumentException($"A packet of {ms} ms takes {samples} samples per channel, not {given}.", "frameSize");
    }

    /// <summary>The coded bandwidth (OPUS_SET_BANDWIDTH), or null for automatic (the default).</summary>
    public OpusBandwidth? Bandwidth { get; set; }

    /// <summary>The widest automatic bandwidth (OPUS_SET_MAX_BANDWIDTH); libopus' default is fullband.</summary>
    public OpusBandwidth MaxBandwidth { get; set; } = OpusBandwidth.Fullband;

    /// <summary>The signal type hint (OPUS_SET_SIGNAL).</summary>
    public OpusEncoderSignal Signal { get; set; } = OpusEncoderSignal.Auto;

    /// <summary>Forced stream channels (OPUS_SET_FORCE_CHANNELS): null for automatic (the default), 1 or 2.</summary>
    public int? ForceChannels
    {
        get => _forceChannels;
        set => _forceChannels = value is null or 1 || (value == 2 && ChannelCount == 2) ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }
    private int? _forceChannels;

    /// <summary>Expected packet loss in percent (OPUS_SET_PACKET_LOSS_PERC), 0..100: CELT codes the energies more
    /// robustly, SILK its pitch prediction, and <see cref="InbandFec"/> depends on it.</summary>
    public int PacketLossPercent
    {
        get => _lossPercent;
        set => _lossPercent = value is >= 0 and <= 100 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }
    private int _lossPercent;

    /// <summary>OPUS_SET_PREDICTION_DISABLED: frames independent of the previous ones (CELT: no pitch prefilter, intra energy; SILK: the first frame of a packet as after a start).</summary>
    public bool PredictionDisabled { get; set; }

    /// <summary>OPUS_SET_PHASE_INVERSION_DISABLED: no stereo phase inversion in CELT's band coding (better for downmixing
    /// decoders, slightly worse stereo).</summary>
    public bool PhaseInversionDisabled { get; set; }

    /// <summary>
    /// libopus OPUS_RESET_STATE: the encoder starts over as freshly created (delay buffer, filters, CELT state, mode and
    /// bandwidth history), keeping its settings.
    /// </summary>
    public void Reset()
    {
        _streamChannels = ChannelCount;
        _hybridStereoWidthQ14 = 1 << 14;
        _first = true;
        _mode = ModeHybrid;
        _bandwidth = BwFull;
        _autoBandwidth = 0;
        _rangeFrom = RangeFrom.None;
        ResetSpeech();
        ResetAnalysis();
        _delay.MemSetToZero();
        _hpMem.MemSetToZero();
        _celtResetPending = true;   // the CELT state resets before the next frame
    }

    /// <summary>The input's significant bits (OPUS_SET_LSB_DEPTH), 8..24; int16 input caps it at 16 as libopus does.</summary>
    public int LsbDepth
    {
        get => _lsbDepth;
        set => _lsbDepth = value is >= 8 and <= 24 ? value : throw new ArgumentOutOfRangeException(nameof(value));
    }
    private int _lsbDepth = 24;

    // ---- a stream of a multistream packet (OpusMultistreamEncoderGpu) ----

    /// <summary>OPUS_SET_LFE: the channel of low frequencies of a surround sound. Narrowband, and CELT codes only its first bands.</summary>
    internal bool Lfe { get; set; }

    /// <summary>OPUS_SET_ENERGY_MASK: the work view has the energy mask of the packet (at <see cref="CeltEncoderGpu.WMask"/>, by an earlier kernel).</summary>
    internal bool HasEnergyMask { get; set; }

    /// <summary>The CELT encoder's work view, for the kernel that writes the energy mask.</summary>
    internal ArrayView<int> CeltWork => _celtWork.View;

    /// <summary>The encoder's own input buffer, for a kernel that writes the packet's samples.</summary>
    internal ArrayView<short> EnsureInput(int samples) => _dInput.Ensure(samples).SubView(0, samples);

    /// <summary>From how many bytes on the limit for a packet of <paramref name="frameSize"/> samples changes nothing at all.</summary>
    internal int UnlimitedBytes(int frameSize)
    {
        int most = MaxPacketBytes;
        foreach (int encFrameSize in new[] { SampleRateHz / 50, SilkFrameSize(frameSize) })
        {
            int nbFrames = frameSize / encFrameSize;
            if (nbFrames > 1)
                most = Math.Max(most, nbFrames * (3 * UserBitrateToBitrate(frameSize, MaxPacketBytes) / (3 * 8 * SampleRateHz / encFrameSize)) + MultiFrameHeaderBytes(nbFrames) - nbFrames);
        }
        return most;
    }

    /// <summary>The coded frames of a packet, in slots of a buffer: how many, how long (all the same, or -1 if only <see cref="_frameLengths"/> has it), the TOC, the bytes the packet may have,
    /// and those it does have if the host knows (or -1).</summary>
    internal readonly record struct PacketFrames(ArrayView<byte> Slots, int SlotBytes, int Count, int FrameBytes, byte Toc, int MaxBytes, int Length = -1);

    /// <summary>
    /// Append the packet of <paramref name="frames"/> to a multistream packet in <paramref name="packet"/>, whose length so far (or an error) is <paramref name="length"/>[0]
    /// (<paramref name="first"/>: nothing so far). All but the last stream are in the self-delimited framing; a last one at a constant rate fills the packet to
    /// <paramref name="maxBytes"/> (libopus opus_multistream_encode_native).
    /// </summary>
    internal void Append(in PacketFrames frames, ArrayView<byte> packet, ArrayView<int> length, int maxBytes, bool first, bool last)
        => _assembleKernel(1, frames.Slots, _frameLengths.View, packet, length, new PacketForm
        {
            SlotBytes = frames.SlotBytes, Count = frames.Count, Toc = frames.Toc, Pad = last && !Vbr ? 1 : 0, MaxBytes = maxBytes, SelfDelimited = last ? 0 : 1, Continue = first ? 0 : 1,
        });

    // ---- CELT ----

    /// <summary>One celt_encode_with_ec call of the Opus layer: the CTL values on entry and where its input and output are.</summary>
    internal readonly record struct CeltFrameCall(
        int Call, int FrameSize, int Channels, int NbCompressedBytes, int Bitrate, bool Vbr, bool ConstrainedVbr, int Complexity,
        int StartBand, int EndBand, int StreamChannels, int LsbDepth, bool DisablePrefilter, bool ForceIntra, int LossRate,
        bool DisableInv, ArrayView<short> Pcm, ArrayView<byte> Out, int OutAt, ArrayView<int> Length, int LengthAt);

    /// <summary>Replaces the CELT frame encode (tests stand libopus' CELT bytes in here). It must encode
    /// <see cref="CeltFrameCall.Pcm"/> into Out[OutAt..] (at most NbCompressedBytes bytes) and store the byte count at
    /// Length[LengthAt]. Null = CeltEncoderGpu.</summary>
    internal Func<CeltFrameCall, Task>? CeltEncode { get; set; }
    private int _celtCalls;

    // One celt_encode_with_ec call: what differs between the calls for a frame. The rest are settings of the encoder and of the frame (CodeCeltAsync).
    private struct CeltCall
    {
        public int PcmAt, FrameSize, Bytes, Bitrate, StartBand, OutAt, LengthAt;
        public bool Vbr;
    }

    // celt_encode_with_ec on the accelerator: the CTLs go up as one small int view, the frame is coded in place. With a junction it goes on behind SILK's bits.
    private Task CodeCeltAsync(in CeltCall call, ArrayView<byte> output, in Junction? behindSilk = null)
    {
        if (CeltEncode is { } hook)
            return hook(new CeltFrameCall(_celtCalls++, call.FrameSize, ChannelCount, call.Bytes, call.Bitrate, call.Vbr, _celtConstrainedVbr != 0, _complexity, call.StartBand, _celtEnd,
                _streamChannels, Math.Min(16, _lsbDepth), _celtPred <= 1, _celtPred == 0, _lossPercent, PhaseInversionDisabled, _pcmBuf.View.SubView(call.PcmAt, _pcmBuf.View.Length - call.PcmAt), output, call.OutAt,
                _frameLengths.View, call.LengthAt));
        var c = _celtCtlHost;
        void Set(CeltEncoderGpu.Ctl at, int value) => c[(int)at] = value;
        Set(CeltEncoderGpu.Ctl.PcmAt, call.PcmAt);
        Set(CeltEncoderGpu.Ctl.FrameSize, call.FrameSize);
        Set(CeltEncoderGpu.Ctl.CC, ChannelCount);
        Set(CeltEncoderGpu.Ctl.NbCompressedBytes, call.Bytes);
        Set(CeltEncoderGpu.Ctl.Bitrate, call.Bitrate);
        Set(CeltEncoderGpu.Ctl.Vbr, call.Vbr ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.ConstrainedVbr, _celtConstrainedVbr);
        Set(CeltEncoderGpu.Ctl.Complexity, _complexity);
        Set(CeltEncoderGpu.Ctl.Start, call.StartBand);
        Set(CeltEncoderGpu.Ctl.End, _celtEnd);
        Set(CeltEncoderGpu.Ctl.C, _streamChannels);
        Set(CeltEncoderGpu.Ctl.LsbDepth, Math.Min(16, _lsbDepth));                 // opus_encode: int16 input = 16 bits
        Set(CeltEncoderGpu.Ctl.DisablePf, _celtPred <= 1 ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.ForceIntra, _celtPred == 0 ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.Lfe, Lfe ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.HasMask, _celtMask ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.DisableInv, PhaseInversionDisabled ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.LossRate, _lossPercent);
        Set(CeltEncoderGpu.Ctl.Upsample, 48000 / SampleRateHz);
        Set(CeltEncoderGpu.Ctl.OutAt, call.OutAt);
        Set(CeltEncoderGpu.Ctl.LengthAt, call.LengthAt);
        Set(CeltEncoderGpu.Ctl.Continue, behindSilk != null ? 1 : 0);
        Set(CeltEncoderGpu.Ctl.SilkSignal, _celtSignal);
        Set(CeltEncoderGpu.Ctl.SilkOffset, _celtOffset);
        TellCelt(c);
        _celtCtl.View.CopyFromCPU(c);
        if (behindSilk is { } junction) _speech!.Junction(1, _silk!.Work, _celtCtl.View, output, _frameLengths.View, junction);
        foreach (var stage in _celtStageKernels)
            stage(1, _celtCtl.View, _pcmBuf.View, _celtState.View, _celtWork.View, output, _frameLengths.View, _celtMode, _pvqU.View);
        return Task.CompletedTask;
    }

    // OPUS_RESET_STATE of the CELT encoder; SILK's information, the analysis and the energy mask are part of the state it clears
    private void ResetCelt()
    {
        _celtResetKernel(1, _celtState.View);
        _celtSignal = _celtOffset = 0;
        _celtSound = default;
        _celtMask = false;
    }

    /// <summary>
    /// Encode one packet of <paramref name="frameSize"/> samples per channel (2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms)
    /// of interleaved int16 PCM. <paramref name="maxPacketBytes"/> is libopus' out_data_bytes (the packet never exceeds
    /// it, nor 1276 bytes per 20 ms frame). Returns the packet; only its bytes come back from the accelerator.
    /// </summary>
    public Task<byte[]> EncodePacketAsync(ReadOnlyMemory<short> pcm, int frameSize, int maxPacketBytes = 4000)
        => EncodeAsync(pcm, frameSize, maxPacketBytes);

    /// <summary>
    /// Encode one packet whose interleaved int16 PCM is already on the accelerator (<paramref name="frameSize"/> samples
    /// per channel at the start of <paramref name="pcm"/>). The packet stays on the accelerator in
    /// <paramref name="packetOut"/> (at least <paramref name="maxPacketBytes"/> bytes, capped at 1276 * frames); returns
    /// its length.
    /// </summary>
    public async Task<int> EncodePacketAsync(ArrayView1D<short, Stride1D.Dense> pcm, int frameSize, ArrayView1D<byte, Stride1D.Dense> packetOut,
        int maxPacketBytes = 4000)
    {
        if (pcm.Length < (long)frameSize * ChannelCount) throw new ArgumentException("pcm holds fewer than frameSize samples per channel.", nameof(pcm));
        int length = await EncodeDeviceAsync(pcm, frameSize, maxPacketBytes);
        if (packetOut.Length < length) throw new ArgumentException($"packetOut must hold {length} bytes.", nameof(packetOut));
        packetOut.SubView(0, length).CopyFrom(_packet.View.SubView(0, length));
        return length;
    }

    /// <summary>The encoder's final range after the last packet (libopus OPUS_GET_FINAL_RANGE): a decoder's final range
    /// on the same packet must equal it. 0 after a packet too small to code anything.</summary>
    public async Task<uint> GetFinalRangeAsync()
    {
        if (_rangeFrom == RangeFrom.None) return 0;
        if (_rangeFrom == RangeFrom.Celt) return (uint)(await _celtState.View.SubView(CeltEncoderGpu.SRng, 1).CopyToHostAsync())[0];
        var r = await _ranges!.View.SubView(0, 2).CopyToHostAsync();
        return (uint)(_rangeFrom == RangeFrom.Both ? r[0] ^ r[1] : r[0]);
    }

    // Where the final range is: in the CELT state, or in _ranges, without or with the redundant frame's
    private enum RangeFrom { None, Celt, Speech, Both }
    private RangeFrom _rangeFrom;

    // ---- encode ----

    /// <summary>
    /// Encode one packet of <paramref name="frameSize"/> samples per channel (2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms)
    /// from interleaved int16 PCM; at most <paramref name="maxPacketBytes"/> bytes (libopus' out_data_bytes).
    /// </summary>
    internal async Task<byte[]> EncodeAsync(ReadOnlyMemory<short> pcm, int frameSize, int maxPacketBytes)
    {
        if (pcm.Length < (long)frameSize * ChannelCount) throw new ArgumentException("pcm holds fewer than frameSize samples per channel.", nameof(pcm));
        var dPcm = _dInput.Ensure((long)frameSize * ChannelCount);
        dPcm.SubView(0, (long)frameSize * ChannelCount).CopyFromCPU(pcm.Span[..(frameSize * ChannelCount)].ToArray());
        int length = await EncodeDeviceAsync(dPcm, frameSize, maxPacketBytes);
        return await DeviceTransfer.DownloadAsync(_packet.View, length);
    }

    /// <summary>Encode one packet from int16 PCM already on the accelerator and read back only the packet.</summary>
    internal async Task<byte[]> EncodePacketToHostAsync(ArrayView<short> pcm, int frameSize, int maxPacketBytes)
    {
        int length = await EncodeDeviceAsync(pcm, frameSize, maxPacketBytes);
        return await DeviceTransfer.DownloadAsync(_packet.View, length);
    }

    // Leaves the packet in _packet; returns its length.
    private async Task<int> EncodeDeviceAsync(ArrayView<short> pcm, int frameSize, int outDataBytes)
    {
        var f = await EncodeFramesAsync(pcm, PacketSamples(frameSize), outDataBytes, new HeardInput(pcm, ChannelCount, 0, ChannelCount - 1, frameSize));
        var packet = _packet.Ensure(Math.Max(f.MaxBytes, 1));
        _assembleKernel(1, f.Slots, _frameLengths.View, packet, _packetLength.View,
            new PacketForm { SlotBytes = f.SlotBytes, Count = f.Count, Toc = f.Toc, Pad = Vbr ? 0 : 1, MaxBytes = f.MaxBytes });
        if (f.Length >= 0) return f.Length;
        var len = await _packetLength.View.SubView(0, 1).CopyToHostAsync();
        if (len[0] <= 0)
        {
            _rangeFrom = RangeFrom.None;
            throw new InvalidOperationException($"Opus packet assembly failed ({len[0]}).");
        }
        return len[0];
    }

    /// <summary>
    /// opus_encode_native up to the coded frames: the packet around them is the caller's (<see cref="EncodeDeviceAsync"/>, <see cref="Append"/>). It returns before the
    /// accelerator has done the work, and for CELT frames it reads nothing back.
    /// </summary>
    internal async Task<PacketFrames> EncodeFramesAsync(ArrayView<short> pcm, int frameSize, int outDataBytes, HeardInput heard)
    {
        int fs = SampleRateHz, ch = ChannelCount;
        if (!ValidFrameSize(frameSize)) throw new ArgumentOutOfRangeException(nameof(frameSize), "2.5, 5, 10, 20, 40, 60, 80, 100 or 120 ms.");
        if (outDataBytes <= 0) throw new ArgumentOutOfRangeException(nameof(outDataBytes));
        int maxDataBytes = Math.Min(MaxPacketBytes, outDataBytes);
        if (maxDataBytes == 1 && fs == frameSize * 10) throw new ArgumentException("100 ms cannot be encoded in 1 byte.");
        await EnsureKernelsAsync();
        if (_celtResetPending)
        {
            _celtResetKernel(1, _celtState.View);
            _celtResetPending = false;
        }
        _celtMask = HasEnergyMask;
        await AnalyseAsync(pcm, frameSize, heard);
        if (SpeechPossible) await EnsureSpeechAsync();
        bool widthCounts = SpeechPossible && Mode == OpusEncoderMode.Auto && ch == 2 && _forceChannels != 1;
        if (widthCounts) _speech!.StereoWidth(1, pcm, _widthMem!.View, frameSize, fs / frameSize);

        int bitrate = UserBitrateToBitrate(frameSize, maxDataBytes);
        int frameRate = fs / frameSize;
        int cbrBytes = -1;
        if (!Vbr)
        {
            int frameRate12 = 12 * fs / frameSize;
            cbrBytes = Math.Min((12 * bitrate / 8 + frameRate12 / 2) / frameRate12, maxDataBytes);
            bitrate = cbrBytes * frameRate12 * 8 / 12;
            maxDataBytes = Math.Max(1, cbrBytes);
        }
        _rangeFrom = RangeFrom.None;                                               // st->rangeFinal = 0
        if (maxDataBytes < 3 || bitrate < 3 * frameRate * 8 || (frameRate < 50 && (maxDataBytes * frameRate < 300 || bitrate < 2400)))
            return EncodeTooSmall(frameRate, maxDataBytes, outDataBytes);

        int equivRate = ComputeEquivRate(bitrate, ch, frameRate, Vbr, 0);
        int voiceEst = VoiceEstimate();
        if (_forceChannels is int forced && ch == 2)
            _streamChannels = forced;
        else if (ch == 2)
        {
            int stereoThreshold = StereoMusicThreshold + ((voiceEst * voiceEst * (StereoVoiceThreshold - StereoMusicThreshold)) >> 14);
            stereoThreshold += _streamChannels == 2 ? -1000 : 1000;
            _streamChannels = equivRate > stereoThreshold ? 2 : 1;
        }
        else
            _streamChannels = ch;
        equivRate = ComputeEquivRate(bitrate, _streamChannels, frameRate, Vbr, 0);
        _mode = await ChooseModeAsync(frameSize, frameRate, maxDataBytes, equivRate, voiceEst);

        // A change between CELT and the others gets a redundant frame; to CELT the change comes a packet later.
        bool redundancy = false, celtToSilk = false, toCelt = false;
        if (_prevMode > 0 && (_mode == ModeCelt) != (_prevMode == ModeCelt))
        {
            celtToSilk = _mode != ModeCelt;
            redundancy = celtToSilk || frameSize >= fs / 100;
            if (redundancy && !celtToSilk)
            {
                _mode = _prevMode;
                toCelt = true;
            }
        }
        // From stereo to mono SILK takes one more stereo packet, with a width that goes to zero.
        _toMono = _streamChannels == 1 && _prevChannels == 2 && !_toMono && _mode != ModeCelt && _prevMode != ModeCelt;
        if (_toMono) _streamChannels = 2;
        equivRate = ComputeEquivRate(bitrate, _streamChannels, frameRate, Vbr, _mode);
        int prefill = 0;
        if (_mode != ModeCelt && _prevMode == ModeCelt)
        {
            ResetSilk();
            prefill = 1;
        }

        // Automatic (rate-dependent) bandwidth selection: for CELT with every packet, for SILK when the signal allows a change.
        if (_mode == ModeCelt || _first || _allowBandwidthSwitch)
        {
            bool stereoTables = ch == 2 && _forceChannels != 1;
            var voice = stereoTables ? StereoVoiceBandwidthThresholds : MonoVoiceBandwidthThresholds;
            var music = stereoTables ? StereoMusicBandwidthThresholds : MonoMusicBandwidthThresholds;
            int bandwidth = BwFull;
            do
            {
                int i = 2 * (bandwidth - BwMedium);
                int threshold = music[i] + ((voiceEst * voiceEst * (voice[i] - music[i])) >> 14);
                int hysteresis = music[i + 1] + ((voiceEst * voiceEst * (voice[i + 1] - music[i + 1])) >> 14);
                if (!_first)
                    threshold += _autoBandwidth >= bandwidth ? -hysteresis : hysteresis;
                if (equivRate >= threshold) break;
            }
            while (--bandwidth > BwNarrow);
            if (bandwidth == BwMedium) bandwidth = BwWide;
            _bandwidth = _autoBandwidth = bandwidth;
            // SILK goes to superwideband only from wideband, with its transition filter off
            if (!_first && _mode != ModeCelt && !_widebandWithoutFilter && _bandwidth > BwWide) _bandwidth = BwWide;
        }
        int maxBandwidth = BandwidthCode(MaxBandwidth);
        if (_bandwidth > maxBandwidth) _bandwidth = maxBandwidth;
        if (Bandwidth is OpusBandwidth user) _bandwidth = BandwidthCode(user);
        if (_mode != ModeCelt && frameRate * maxDataBytes * 8 < 15000) _bandwidth = Math.Min(_bandwidth, BwWide);   // no hybrid below what is safe
        if (fs <= 24000 && _bandwidth > BwSuperWide) _bandwidth = BwSuperWide;
        if (fs <= 16000 && _bandwidth > BwWide) _bandwidth = BwWide;
        if (fs <= 12000 && _bandwidth > BwMedium) _bandwidth = BwMedium;
        if (fs <= 8000 && _bandwidth > BwNarrow) _bandwidth = BwNarrow;
        LimitToDetectedBandwidth(equivRate);
        _lbrrCoded = DecideFec(equivRate);
        if (_mode == ModeCelt && _bandwidth == BwMedium) _bandwidth = BwWide;     // CELT has no mediumband
        if (Lfe) _bandwidth = BwNarrow;
        if (_mode != ModeCelt) _mode = _bandwidth > BwWide ? ModeHybrid : ModeSilk;

        if ((frameSize > fs / 50 && _mode != ModeSilk) || frameSize > 3 * fs / 50)
        {
            // Frames of 20 ms, or for SILK of 40 or 60, repacketized.
            int encFrameSize = _mode == ModeSilk ? SilkFrameSize(frameSize) : fs / 50;
            int nbFrames = frameSize / encFrameSize;
            int maxHeaderBytes = MultiFrameHeaderBytes(nbFrames);
            int repacketizeLen = Vbr || _userBitrate == BitrateMax ? outDataBytes : Math.Min(cbrBytes, outDataBytes);
            int maxLenSum = nbFrames + repacketizeLen - maxHeaderBytes;
            // curr_max = IMIN(max_len_sum - tot_size, ...) never binds: every frame is at most the first term.
            int currMax = Math.Min(3 * bitrate / (3 * 8 * fs / encFrameSize), maxLenSum / nbFrames);
            var slots = _frames.Ensure((long)currMax * nbFrames);
            // (libopus leaves force_channels at 1 after a packet with toMono, which keeps a stream in mono for good; the setting stays what it is here.)
            bool toMono = _toMono;
            _toMono = false;
            int silent = 0, bytes = 0, bandwidth = _bandwidth;
            bool analysed = _packetEnergy != null;
            _packetEnergy = null;                                              // every frame has its own
            if (analysed) _analysis!.Position = _packetStart;
            for (int i = 0; i < nbFrames; i++)
            {
                if (analysed) _sound = _analysis!.Next(encFrameSize);
                bool last = i == nbFrames - 1, frameToCelt = toCelt && last;
                var f = await EncodeFrameAsync(pcm.SubView((long)i * ch * encFrameSize), encFrameSize, currMax, bitrate, equivRate, slots, i * currMax, i,
                    redundancy && (frameToCelt || (!toCelt && i == 0)), celtToSilk, prefill, frameToCelt, !last);
                if (f.Bytes == 0) silent++;
                bytes = i == 0 || bytes == f.Bytes ? f.Bytes : -1;
                if (i == 0) bandwidth = f.Bandwidth;
            }
            _toMono = toMono;
            byte toc = GenToc(_mode, fs / encFrameSize, bandwidth, _streamChannels);
            int empty = silent < nbFrames ? -1 : nbFrames == 2 ? 1 : 2;             // a packet of silence is not padded
            return new PacketFrames(slots, currMax, nbFrames, bytes, toc, empty < 0 ? repacketizeLen : empty, empty);
        }
        else
        {
            var slots = _frames.Ensure(maxDataBytes);
            var f = await EncodeFrameAsync(pcm, frameSize, maxDataBytes, bitrate, equivRate, slots, 0, 0, redundancy, celtToSilk, prefill, toCelt, false);
            byte toc = GenToc(_mode, frameRate, f.Bandwidth, _streamChannels);
            return f.Bytes == 0 ? new PacketFrames(slots, maxDataBytes, 1, 0, toc, 1, 1) : new PacketFrames(slots, maxDataBytes, 1, f.Bytes, toc, maxDataBytes);
        }
    }

    // SILK's frames in a packet that is longer than 60 ms: 80 ms are two of 40, 120 two of 60, 100 five of 20. Shorter ones are one frame.
    private int SilkFrameSize(int frameSize)
    {
        int fs = SampleRateHz;
        return frameSize <= 3 * fs / 50 ? frameSize : frameSize == 2 * fs / 25 ? fs / 25 : frameSize == 3 * fs / 25 ? 3 * fs / 50 : fs / 50;
    }

    // hp_cutoff's coefficients (silk_biquad_alt's) for a cutoff in Hz
    private HpBiquad HighPass(int cutoffHz)
    {
        int fcQ19 = (int)((short)FixConst(1.5 * 3.14159 / 1000, 19) * (short)cutoffHz) / (SampleRateHz / 1000);
        int rQ28 = FixConst(1.0, 28) - FixConst(0.92, 9) * fcQ19;
        int rQ22 = rQ28 >> 6;
        return new HpBiquad { B0 = rQ28, B1 = -rQ28 << 1, B2 = rQ28, A0 = SmulWW(rQ22, SmulWW(fcQ19, fcQ19) - FixConst(2.0, 22)), A1 = SmulWW(rQ22, rQ22) };
    }

    // Where the 2.5 ms before a change of modes are in _pcmBuf
    private int TailAt => (_delayCompensation + 3 * SampleRateHz / 50) * ChannelCount;

    // max_header_bytes of a packet of several frames
    private static int MultiFrameHeaderBytes(int nbFrames) => nbFrames == 2 ? 3 : 2 + (nbFrames - 1) * 2;

    // What a frame came to: its bytes if the host knows them (0: nothing to send, -1: only _frameLengths has it), and the bandwidth it has.
    private readonly record struct FrameResult(int Bytes, int Bandwidth);

    // opus_encode_frame_native: the frame's bytes go to slots[slotAt..], their count to _frameLengths[frame].
    private async Task<FrameResult> EncodeFrameAsync(ArrayView<short> pcm, int frameSize, int maxDataBytes, int bitrate, int equivRate,
        ArrayView<byte> slots, int slotAt, int frame, bool redundancy, bool celtToSilk, int prefill, bool toCelt, bool nonfinal)
    {
        int ch = ChannelCount, fs = SampleRateHz, frameRate = fs / frameSize, payload = maxDataBytes - 1;
        int totalBuffer = Application == OpusEncoderApplication.RestrictedLowDelay ? 0 : _delayCompensation;
        bool hybrid = _mode == ModeHybrid, speech = _mode != ModeCelt;
        int activity = speech || Dtx ? await ActivityAsync(pcm, frameSize) : -1;
        var s = new SpeechFrame { Activity = activity, Redundancy = redundancy && speech, CeltToSilk = celtToSilk, Prefill = prefill, HbGain = 32767, Bandwidth = _bandwidth, Sent = true };
        if (_silkBwSwitch)
        {
            // SILK's rate changes here; the last frame had the redundant one before the change, this one has it after
            s.Redundancy = speech;
            s.CeltToSilk = true;
            s.Prefill = 2;
            _silkBwSwitch = false;
        }
        if (s.Redundancy) s.RedundancyBytes = RedundancyBytes(maxDataBytes, bitrate, frameRate, _streamChannels);
        if (s.RedundancyBytes == 0) s.Redundancy = false;

        // pcm_buf = the delay buffer's tail, then this frame high-passed (VOIP) or DC-rejected.
        if (totalBuffer > 0) _delayHeadKernel(totalBuffer * ch, _pcmBuf.View, _delay.View, (_encoderBuffer - totalBuffer) * ch, 0);
        _hpSmooth2 = SilkMacros.silk_SMLAWB(_hpSmooth2, (speech ? _hpSmooth1 : HpSmoothStart) - _hpSmooth2, 983);    // SILK_FIX_CONST(VARIABLE_HP_SMTH_COEF2, 16)
        if (Application == OpusEncoderApplication.Voip)
            _hpCutoffKernel(ch, pcm, 0, _pcmBuf.View, totalBuffer * ch, _hpMem.View, frameSize, ch, HighPass(SilkLog2Gpu.Log2LinQ7(_hpSmooth2 >> 8)));
        else
            _dcRejectKernel(ch, pcm, 0, _pcmBuf.View, totalBuffer * ch, _hpMem.View, frameSize, ch, CeltIlog2(fs / (3 * 4)));

        if (speech)
        {
            s = await EncodeSpeechAsync(s, frameSize, maxDataBytes, bitrate, totalBuffer, slots, slotAt, nonfinal);
            if (!s.Sent)
            {
                _frameLengths.View.SubView(frame, 1).MemSetToZero();
                _rangeFrom = RangeFrom.None;
                return new FrameResult(0, s.Bandwidth);
            }
        }

        // CELT CTLs the Opus layer sets for this frame.
        _celtEnd = s.Bandwidth switch { BwNarrow => 13, BwMedium or BwWide => 17, BwSuperWide => 19, _ => 21 };
        if (_mode != ModeSilk) _celtPred = PredictionDisabled ? 0 : 2;         // CELT_SET_PREDICTION

        // CELT starts over with the 2.5 ms before a frame of another mode
        bool celtStarts = _mode != ModeSilk && _mode != _prevMode && _prevMode > 0;
        if (celtStarts) _delayHeadKernel(fs / 400 * ch, _pcmBuf.View, _delay.View, (_encoderBuffer - totalBuffer - fs / 400) * ch, TailAt);

        // The delay buffer keeps the newest encoder_buffer samples of pcm_buf (before the fades).
        _delayUpdateKernel(ch, _delay.View, _pcmBuf.View, _encoderBuffer, frameSize, totalBuffer, ch);

        int inc = 48000 / fs, overlap = CeltModeTables.Window.Length / inc;
        if (_prevHbGain < 32767 || s.HbGain < 32767)
            _speech!.GainFade(frameSize * ch, _pcmBuf.View, _window.View, new Fade { Channels = ch, G1 = _prevHbGain, G2 = s.HbGain, Overlap = overlap, Inc = inc });
        _prevHbGain = s.HbGain;

        // Stereo width reduction at low rates (by the equivalent rate; a hybrid stereo frame has SILK's own width).
        int stereoWidthQ14 = hybrid && _streamChannels == 2 ? s.StereoWidthQ14
            : equivRate > 32000 ? 16384 : equivRate < 16000 ? 0 : 16384 - 2048 * (32000 - equivRate) / (equivRate - 14000);
        if (ch == 2 && !HasEnergyMask && (_hybridStereoWidthQ14 < (1 << 14) || stereoWidthQ14 < (1 << 14)))
        {
            int g1 = _hybridStereoWidthQ14 == 16384 ? 32767 : _hybridStereoWidthQ14 << 1;
            int g2 = stereoWidthQ14 == 16384 ? 32767 : stereoWidthQ14 << 1;
            _stereoFadeKernel(frameSize, _pcmBuf.View, _window.View, 32767 - g1, 32767 - g2, overlap, inc);
            _hybridStereoWidthQ14 = stereoWidthQ14;
        }

        // Is there room to say so, SILK's packet says whether it has a redundant frame.
        var junction = new Junction { Hybrid = hybrid ? 1 : 0, OutAt = slotAt, Storage = payload, Frame = frame };
        if (speech && s.Coder.Tell + 17 + (hybrid ? 20 : 0) <= 8 * payload)
        {
            junction.Flags = 1;
            if (hybrid) s.Coder.Flag(s.Redundancy, 12);
            if (s.Redundancy)
            {
                s.Coder.Flag(s.CeltToSilk, 1);
                int most = payload - ((s.Coder.Tell + (hybrid ? 8 + 3 : 0) + 7) >> 3);     // hybrid: 8 bits for the length, a few for CELT
                s.RedundancyBytes = Math.Min(RedundantBytes, Math.Max(2, Math.Min(most, s.RedundancyBytes)));
            }
        }
        else s.Redundancy = false;
        if (!s.Redundancy)
        {
            _silkBwSwitch = false;
            s.RedundancyBytes = 0;
        }
        junction.Redundancy = s.Redundancy ? 1 : 0;
        junction.CeltToSilk = s.CeltToSilk ? 1 : 0;
        junction.RedundancyBytes = s.RedundancyBytes;
        bool busted = speech && s.Coder.Tell > 8 * payload;                    // SILK took more than there is: the frame is given up
        junction.Busted = busted ? 1 : 0;
        if (s.Redundancy || _mode != ModeSilk) _celtSound = _sound;
        if (hybrid)
        {
            _celtSignal = s.Signal;
            _celtOffset = s.OffsetQ10;
        }

        void KeepRange(int at) => _ranges!.View.SubView(at, 1).CopyFrom(_celtState.View.SubView(CeltEncoderGpu.SRng, 1));
        const int Unread = MaxFrames;                                          // the length of a frame that is not in the packet by itself
        if (s.Redundancy && s.CeltToSilk)
        {
            await CodeCeltAsync(new CeltCall { FrameSize = fs / 200, Bytes = s.RedundancyBytes, Bitrate = BitrateMax, LengthAt = Unread }, _redundant!.View);
            KeepRange(1);
            ResetCelt();
        }

        if (_mode == ModeSilk || busted)
            _speech!.Junction(1, _silk!.Work, _celtCtl.View, slots, _frameLengths.View, junction);
        if (_mode != ModeSilk)
        {
            int celtRate = BitrateMax;
            if (Vbr)
            {
                int rate = hybrid ? bitrate - s.SilkRate : bitrate;
                _celtConstrainedVbr = VbrConstraint && !hybrid ? 1 : 0;
                if (rate > 500) celtRate = Math.Min(rate, 260000 * ChannelCount);            // CELT's own limits (its OPUS_SET_BITRATE)
            }
            var call = new CeltCall
            {
                FrameSize = frameSize, Bytes = payload - s.RedundancyBytes, Bitrate = celtRate, Vbr = Vbr, StartBand = speech ? 17 : 0, OutAt = slotAt, LengthAt = frame,
            };
            if (celtStarts)
            {
                ResetCelt();
                var before = call;
                before.PcmAt = TailAt;
                before.FrameSize = fs / 400;
                before.Bytes = 2;
                before.OutAt = DummyAt;
                before.LengthAt = Unread;
                await CodeCeltAsync(before, _redundant!.View);
                _celtPred = 0;
            }
            // Every budget under 3 bytes went the way of the packet that is too small, and CELT never writes past its bytes, so only SILK can bust the frame.
            if (!busted) await CodeCeltAsync(call, slots, hybrid ? junction : null);
        }

        bool final = !nonfinal && speech && !busted;
        if (final && hybrid) KeepRange(0);
        else if (final) _ranges!.View.SubView(0, 1).CopyFrom(_silk!.Work.SubView(SilkEncoderGpu.RangeCoderAt + 5, 1));
        if (s.Redundancy && !s.CeltToSilk)
        {
            // The last 5 ms as CELT, from the 2.5 ms before them on: the start of the CELT frames to come, or the bridge over a change of SILK's rate
            ResetCelt();
            _celtPred = 0;
            await CodeCeltAsync(new CeltCall { PcmAt = ch * (frameSize - fs / 200 - fs / 400), FrameSize = fs / 400, Bytes = 2, Bitrate = BitrateMax, OutAt = DummyAt, LengthAt = Unread }, _redundant!.View);
            await CodeCeltAsync(new CeltCall { PcmAt = ch * (frameSize - fs / 200), FrameSize = fs / 200, Bytes = s.RedundancyBytes, Bitrate = BitrateMax, LengthAt = Unread }, _redundant!.View);
            if (final) KeepRange(1);
        }
        if (s.Redundancy) _speech!.Append(1, slots, _frameLengths.View, _redundant!.View, slotAt, frame, s.RedundancyBytes);
        _rangeFrom = busted ? RangeFrom.None : !speech ? RangeFrom.Celt : s.Redundancy ? RangeFrom.Both : RangeFrom.Speech;

        _prevMode = toCelt ? ModeCelt : _mode;
        _prevChannels = _streamChannels;
        _first = false;
        if (LeaveOut(activity, 2000 * frameSize / fs))
        {
            _frameLengths.View.SubView(frame, 1).MemSetToZero();
            _rangeFrom = RangeFrom.None;
            return new FrameResult(0, s.Bandwidth);
        }
        return new FrameResult(busted ? 1 : Vbr || _mode == ModeSilk ? -1 : Math.Min(1275, payload), s.Bandwidth);
    }

    // The packet too small to code anything (libopus' 'PLC' frame): the TOC, and for CBR padding to the budget.
    private PacketFrames EncodeTooSmall(int frameRate, int maxDataBytes, int outDataBytes)
    {
        int tocMode = _mode;
        int bw = _bandwidth == 0 ? BwNarrow : _bandwidth;
        int packetCode = 0, numMultiframes = 0;
        if (tocMode == 0) tocMode = ModeSilk;
        if (frameRate > 100) tocMode = ModeCelt;
        if (frameRate == 25 && tocMode != ModeSilk)
        {
            frameRate = 50;
            packetCode = 1;
        }
        if (frameRate <= 16)
        {
            if (outDataBytes == 1 || (tocMode == ModeSilk && frameRate != 10))
            {
                tocMode = ModeSilk;
                packetCode = frameRate <= 12 ? 1 : 0;
                frameRate = frameRate == 12 ? 25 : 16;
            }
            else
            {
                numMultiframes = 50 / frameRate;
                frameRate = 50;
                packetCode = 3;
            }
        }
        if (tocMode == ModeSilk && bw > BwWide) bw = BwWide;
        else if (tocMode == ModeCelt && bw == BwMedium) bw = BwNarrow;
        else if (tocMode == ModeHybrid && bw <= BwSuperWide) bw = BwSuperWide;
        byte toc = GenToc(tocMode, frameRate, bw, _streamChannels);
        // data = TOC | code (+ the frame count) = that many empty frames; opus_packet_pad re-frames it the same way.
        int frames = packetCode == 3 ? numMultiframes : packetCode == 1 ? 2 : 1;
        int ret = packetCode <= 1 ? 1 : 2;
        maxDataBytes = Math.Max(maxDataBytes, ret);
        _frameLengths.View.SubView(0, frames).MemSetToZero();
        int length = Vbr ? ret : maxDataBytes;
        return new PacketFrames(_frames.Ensure(1), 0, frames, 0, toc, length, length);
    }

    private int UserBitrateToBitrate(int frameSize, int maxDataBytes)
    {
        if (frameSize == 0) frameSize = SampleRateHz / 400;
        int b = _userBitrate == BitrateAuto ? 60 * SampleRateHz / frameSize + SampleRateHz * ChannelCount
            : _userBitrate == BitrateMax ? maxDataBytes * 8 * SampleRateHz / frameSize
            : _userBitrate;
        return b;
    }

    private int ComputeEquivRate(int bitrate, int channels, int frameRate, bool vbr, int mode)
    {
        int equiv = bitrate;
        if (frameRate > 50) equiv -= (40 * channels + 20) * (frameRate - 50);
        if (!vbr) equiv -= equiv / 12;
        equiv = equiv * (90 + _complexity) / 100;
        if (mode is ModeSilk or ModeHybrid)
        {
            if (_complexity < 2) equiv = equiv * 4 / 5;
            equiv -= equiv * _lossPercent / (6 * _lossPercent + 10);
        }
        else if (mode == ModeCelt)
        {
            if (_complexity < 5) equiv = equiv * 9 / 10;
        }
        else
            equiv -= equiv * _lossPercent / (12 * _lossPercent + 20);              // mode not known yet
        return equiv;
    }

    internal bool ValidFrameSize(int n)
    {
        int fs = SampleRateHz;
        return 400 * n == fs || 200 * n == fs || 100 * n == fs || 50 * n == fs || 25 * n == fs || 50 * n == 3 * fs
            || 50 * n == 4 * fs || 50 * n == 5 * fs || 50 * n == 6 * fs;
    }

    private static int BandwidthCode(OpusBandwidth b) => b switch
    {
        OpusBandwidth.Narrowband => BwNarrow, OpusBandwidth.Mediumband => BwMedium, OpusBandwidth.Wideband => BwWide,
        OpusBandwidth.Superwideband => BwSuperWide, _ => BwFull,
    };

    // gen_toc
    private static byte GenToc(int mode, int frameRate, int bandwidth, int channels)
    {
        int period = 0;
        while (frameRate < 400)
        {
            frameRate <<= 1;
            period++;
        }
        int toc;
        if (mode == ModeSilk)
            toc = ((bandwidth - BwNarrow) << 5) | ((period - 2) << 3);
        else if (mode == ModeCelt)
            toc = 0x80 | (Math.Max(0, bandwidth - BwMedium) << 5) | (period << 3);
        else
            toc = 0x60 | ((bandwidth - BwSuperWide) << 4) | ((period - 2) << 3);
        return (byte)(toc | (channels == 2 ? 4 : 0));
    }

    private static int FixConst(double c, int q) => (int)(c * (1L << q) + 0.5);

    private static int SmulWW(int a, int b) => (int)((long)a * b >> 16);           // OPUS_FAST_INT64 (64-bit builds)

    private static int CeltIlog2(int x) => 31 - System.Numerics.BitOperations.LeadingZeroCount((uint)x);

    // ---- kernels ----

    /// <summary>hp_cutoff's biquad coefficients (Q28), a kernel argument (public for the kernel loaders).</summary>
    public struct HpBiquad
    {
        /// <summary>MA coefficients.</summary>
        public int B0, B1, B2;
        /// <summary>AR coefficients.</summary>
        public int A0, A1;
    }

    // pcm_buf[at + i] = delay_buffer[from + i]
    private static void DelayHeadKernel(Index1D i, ArrayView<short> pcmBuf, ArrayView<short> delay, int from, int at)
        => pcmBuf[at + i] = delay[from + i];

    // dc_reject (fixed point), one thread per channel: out = in - (its 3 Hz lowpass).
    private static void DcRejectKernel(Index1D c, ArrayView<short> input, int inAt, ArrayView<short> output, int outAt,
        ArrayView<int> hpMem, int len, int channels, int shift)
    {
        int m = hpMem[2 * c];
        int round = 1 << (shift - 1);
        for (int i = 0; i < len; i++)
        {
            int x = input[inAt + channels * i + c] << 14;
            int y = x - m;
            m += (x - m + round) >> shift;                                      // PSHR32(x - hp_mem, shift)
            int v = (y + 8192) >> 14;                                           // PSHR32(y, 14)
            output[outAt + channels * i + c] = (short)(v > 32767 ? 32767 : v < -32767 ? -32767 : v);
        }
        hpMem[2 * c] = m;
    }

    // hp_cutoff = silk_biquad_alt_stride1 / stride2 (the same arithmetic per channel), one thread per channel.
    private static void HpCutoffKernel(Index1D c, ArrayView<short> input, int inAt, ArrayView<short> output, int outAt,
        ArrayView<int> hpMem, int len, int channels, HpBiquad q)
    {
        int s0 = hpMem[2 * c], s1 = hpMem[2 * c + 1];
        int a0L = -q.A0 & 0x3FFF, a0U = -q.A0 >> 14;
        int a1L = -q.A1 & 0x3FFF, a1U = -q.A1 >> 14;
        for (int k = 0; k < len; k++)
        {
            int inval = input[inAt + channels * k + c];
            int out32Q14 = SilkMacros.silk_SMLAWB(s0, q.B0, inval) << 2;
            s0 = s1 + RShiftRound14(SilkMacros.silk_SMULWB(out32Q14, a0L));
            s0 = SilkMacros.silk_SMLAWB(s0, out32Q14, a0U);
            s0 = SilkMacros.silk_SMLAWB(s0, q.B1, inval);
            s1 = RShiftRound14(SilkMacros.silk_SMULWB(out32Q14, a1L));
            s1 = SilkMacros.silk_SMLAWB(s1, out32Q14, a1U);
            s1 = SilkMacros.silk_SMLAWB(s1, q.B2, inval);
            int v = (out32Q14 + (1 << 14) - 1) >> 14;
            output[outAt + channels * k + c] = (short)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
        }
        hpMem[2 * c] = s0;
        hpMem[2 * c + 1] = s1;
    }

    private static int RShiftRound14(int a) => ((a >> 13) + 1) >> 1;

    // The delay buffer update after the high-pass, one thread per channel (the move overlaps, so it runs in order).
    private static void DelayUpdateKernel(Index1D c, ArrayView<short> delay, ArrayView<short> pcmBuf, int encoderBuffer, int frameSize,
        int totalBuffer, int channels)
    {
        int keep = encoderBuffer - frameSize - totalBuffer;
        if (keep > 0)
        {
            for (int i = 0; i < keep; i++)
                delay[i * channels + c] = delay[(i + frameSize) * channels + c];
            for (int i = 0; i < frameSize + totalBuffer; i++)
                delay[(keep + i) * channels + c] = pcmBuf[i * channels + c];
        }
        else
        {
            int from = frameSize + totalBuffer - encoderBuffer;
            for (int i = 0; i < encoderBuffer; i++)
                delay[i * channels + c] = pcmBuf[(from + i) * channels + c];
        }
    }

    // stereo_fade in place on pcm_buf (stereo), g1 / g2 already Q15ONE - g: the side signal scaled down.
    private static void StereoFadeKernel(Index1D i, ArrayView<short> pcm, ArrayView<short> window, int g1, int g2, int overlap, int inc)
    {
        int g = g2;
        if (i < overlap)
        {
            int w0 = window[i * inc];
            int w = (w0 * w0) >> 15;
            g = (w * g2 + (32767 - w) * g1) >> 15;
        }
        int l = pcm[2 * i], r = pcm[2 * i + 1];
        int diff = (short)((l - r) >> 1);                                       // EXTRACT16(HALF32(l - r))
        diff = (g * diff) >> 15;                                                // MULT16_16_Q15
        pcm[2 * i] = (short)(l - diff);
        pcm[2 * i + 1] = (short)(r + diff);
    }

    /// <summary>What <see cref="AssembleKernel"/> makes of the frames (public for the kernel loaders).</summary>
    public struct PacketForm
    {
        /// <summary>Frame f is at f * SlotBytes; there are Count of them, and the TOC byte is Toc.</summary>
        public int SlotBytes, Count, Toc;
        /// <summary>1: code 3 padding fills the packet to MaxBytes. MaxBytes: the most bytes of the packet, with what is in front of it.</summary>
        public int Pad, MaxBytes;
        /// <summary>1: the packet has its own length in it (RFC 6716 appendix B). Continue = 1: it goes behind the outLen[0] bytes there are.</summary>
        public int SelfDelimited, Continue;
    }

    // opus_repacketizer_out_range_impl (no extensions) over the frames of one TOC: frame f is slots[f * SlotBytes ..] with
    // lengths[f] bytes. The length of the packet and what is in front of it (or a negative libopus error) goes to outLen[0].
    private static void AssembleKernel(Index1D _, ArrayView<byte> slots, ArrayView<int> lengths, ArrayView<byte> data, ArrayView<int> outLen, PacketForm form)
    {
        int count = form.Count, toc = form.Toc, pad = form.Pad, slotSize = form.SlotBytes;
        int start = form.Continue != 0 ? outLen[0] : 0;
        if (start < 0) return;                                              // an earlier stream failed
        int maxlen = form.MaxBytes - start;
        for (int f = 0; f < count; f++)
            if (lengths[f] < 0) { outLen[0] = -3; return; }                 // CELT reported an internal error
        int len0 = lengths[0];
        int own = form.SelfDelimited == 0 ? 0 : lengths[count - 1] >= 252 ? 2 : 1;   // self-delimited: the last frame's length too
        int totSize = 0;
        int ptr = start;
        bool code3 = count > 2;
        if (count == 1)
        {
            totSize = own + len0 + 1;
            if (totSize > maxlen) { outLen[0] = -2; return; }
            data[ptr++] = (byte)(toc & 0xFC);
        }
        else if (count == 2)
        {
            int len1 = lengths[1];
            if (len1 == len0)
            {
                totSize = own + 2 * len0 + 1;
                if (totSize > maxlen) { outLen[0] = -2; return; }
                data[ptr++] = (byte)((toc & 0xFC) | 1);
            }
            else
            {
                totSize = own + len0 + len1 + 2 + (len0 >= 252 ? 1 : 0);
                if (totSize > maxlen) { outLen[0] = -2; return; }
                data[ptr++] = (byte)((toc & 0xFC) | 2);
                ptr = EncodeSize(len0, data, ptr);
            }
        }
        if (code3 || (pad != 0 && totSize < maxlen))
        {
            ptr = start;
            totSize = own;
            bool vbr = false;
            for (int i = 1; i < count; i++)
                if (lengths[i] != len0) vbr = true;
            if (vbr)
            {
                totSize += 2;
                for (int i = 0; i < count - 1; i++)
                    totSize += 1 + (lengths[i] >= 252 ? 1 : 0) + lengths[i];
                totSize += lengths[count - 1];
                if (totSize > maxlen) { outLen[0] = -2; return; }
                data[ptr++] = (byte)((toc & 0xFC) | 3);
                data[ptr++] = (byte)(count | 0x80);
            }
            else
            {
                totSize += count * len0 + 2;
                if (totSize > maxlen) { outLen[0] = -2; return; }
                data[ptr++] = (byte)((toc & 0xFC) | 3);
                data[ptr++] = (byte)count;
            }
            int padAmount = pad != 0 ? maxlen - totSize : 0;
            if (padAmount != 0)
            {
                data[start + 1] = (byte)(data[start + 1] | 0x40);
                int nb255s = (padAmount - 1) / 255;
                if (totSize + nb255s + 1 > maxlen) { outLen[0] = -2; return; }
                for (int i = 0; i < nb255s; i++)
                    data[ptr++] = 255;
                data[ptr++] = (byte)(padAmount - 255 * nb255s - 1);
                totSize += padAmount;
            }
            if (vbr)
                for (int i = 0; i < count - 1; i++)
                    ptr = EncodeSize(lengths[i], data, ptr);
        }
        if (own != 0) ptr = EncodeSize(lengths[count - 1], data, ptr);
        for (int f = 0; f < count; f++)
        {
            int n = lengths[f];
            for (int i = 0; i < n; i++)
                data[ptr + i] = slots[f * slotSize + i];
            ptr += n;
        }
        if (pad != 0)
            while (ptr < start + maxlen)
                data[ptr++] = 0;
        outLen[0] = start + totSize;
    }

    // encode_size
    private static int EncodeSize(int size, ArrayView<byte> data, int ptr)
    {
        if (size < 252)
        {
            data[ptr] = (byte)size;
            return ptr + 1;
        }
        int b0 = 252 + (size & 3);
        data[ptr] = (byte)b0;
        data[ptr + 1] = (byte)((size - b0) >> 2);
        return ptr + 2;
    }

    /// <inheritdoc/>
    public void Dispose()
    {
        _delay.Dispose();
        _hpMem.Dispose();
        _pcmBuf.Dispose();
        _window.Dispose();
        _frameLengths.Dispose();
        _packetLength.Dispose();
        _dInput.Dispose();
        _frames.Dispose();
        _packet.Dispose();
        _celtModeBuffer.Dispose();
        _pvqU.Dispose();
        _celtState.Dispose();
        _celtWork.Dispose();
        _analysis?.Dispose();
        _celtCtl.Dispose();
        _silk?.Dispose();
        _widthMem?.Dispose();
        _redundant?.Dispose();
        _ranges?.Dispose();
    }
}

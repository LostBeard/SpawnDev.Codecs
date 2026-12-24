// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The Opus encoder's part for SILK and hybrid frames (libopus src/opus_encoder.c): which mode a packet has, SILK's share of the bits, the redundant 5 ms CELT frame that covers a change
// between the modes or of SILK's rate, and the kernels between SILK (Silk/SilkEncoderStages) and CELT. SILK is read back once a frame (SilkEncoderGpu.Info): what is left of the packet
// then follows on the host, for a redundancy flag costs the same bits whatever the bytes in front of it are (SpeechCoder). The bytes themselves stay on the accelerator.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus.Celt;
using SpawnDev.Codecs.Audio.Opus.Silk;
using SpawnDev.ILGPU;
using System.Numerics;
using System.Runtime.CompilerServices;

namespace SpawnDev.Codecs.Audio.Opus;

/// <summary>Which of Opus's two coders the encoder uses (libopus OPUS_SET_FORCE_MODE, which its public header leaves out).</summary>
public enum OpusEncoderMode
{
    /// <summary>By the bitrate, the signal type, the stereo width and the settings, packet by packet (OPUS_AUTO).</summary>
    Auto,
    /// <summary>SILK, the coder for speech; above 8 kHz of bandwidth with CELT for the upper bands (hybrid). Packets under 10 ms are CELT all the same.</summary>
    Silk,
    /// <summary>CELT, the coder for music and short delays.</summary>
    Celt,
}

/// <summary>Whether SILK packets carry their predecessor once more, coarser, for a decoder that has lost it (OPUS_SET_INBAND_FEC).</summary>
public enum OpusInbandFec
{
    /// <summary>No.</summary>
    Off,
    /// <summary>Yes, from the rate on that <see cref="OpusEncoderGpu.PacketLossPercent"/> makes it worth; <see cref="OpusEncoderMode.Auto"/> then prefers SILK.</summary>
    On,
    /// <summary>As <see cref="On"/>, but <see cref="OpusEncoderMode.Auto"/> does not take SILK for music because of it.</summary>
    KeepMusic,
}

public sealed partial class OpusEncoderGpu
{
    private const int RedundantBytes = 257, DummyAt = 260;                                    // the redundant frame's buffer, and two bytes behind it for frames nobody reads

    // opus_encoder.c mode_thresholds: voice in mono, voice in stereo, music
    private const int ModeVoiceMono = 64000, ModeVoiceStereo = 44000, ModeMusic = 10000;
    // opus_encoder.c fec_thresholds by bandwidth; the hysteresis is 1000 for all
    private static readonly int[] FecThresholds = { 12000, 14000, 16000, 20000, 22000 };
    // compute_silk_rate_for_hybrid: the rate of a channel, then SILK's without / with FEC, each for 10 and 20 ms
    private static readonly int[][] HybridRates =
    {
        new[] { 0, 0, 0, 0, 0 },
        new[] { 12000, 10000, 10000, 11000, 11000 },
        new[] { 16000, 13500, 13500, 15000, 15000 },
        new[] { 20000, 16000, 16000, 18000, 18000 },
        new[] { 24000, 18000, 18000, 21000, 21000 },
        new[] { 32000, 22000, 22000, 28000, 28000 },
        new[] { 64000, 38000, 38000, 50000, 50000 },
    };
    private static readonly int HpSmoothStart = SilkLog2Gpu.Lin2LogQ7(VariableHpMinCutoffHz) << 8;                             // variable_HP_smth2_Q15 at the start, and what CELT goes to
    private static readonly int SilkHpSmoothStart = (SilkLog2Gpu.Lin2LogQ7(VariableHpMinCutoffHz << 16) - (16 << 7)) << 8;     // SILK's variable_HP_smth1_Q15 at the start

    /// <summary>The coder: whichever libopus would take (the default), SILK or CELT. With <see cref="OpusEncoderApplication.Audio"/> and no hint that the sound is speech that is CELT from
    /// about 18 kb/s a stream on. SILK's kernels are loaded with the first packet that needs them.</summary>
    public OpusEncoderMode Mode { get; set; } = OpusEncoderMode.Auto;

    /// <summary>Redundant frames against packet loss (OPUS_SET_INBAND_FEC); only SILK has them.</summary>
    public OpusInbandFec InbandFec { get; set; }

    /// <summary>Discontinuous transmission (OPUS_SET_DTX): during silence SILK sends a packet of one or two bytes for most frames, and a decoder makes the noise itself. At
    /// <see cref="Complexity"/> 10 CELT does too.</summary>
    public bool Dtx { get; set; }

    // The kernels between SILK and CELT; an encoder whose packets are all CELT does not load them.
    private sealed class SpeechKernels
    {
        public Action<Index1D, ArrayView<short>, ArrayView<short>, Fade> GainFade = null!;
        public Action<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Junction> Junction = null!;
        public Action<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, int, int, int> Append = null!;

        public static async Task<SpeechKernels> LoadAsync(Accelerator a)
        {
            var k = new SpeechKernels();
            using var loads = KernelLoadBatch.Scope(a);
            k.GainFade = await KernelLoadTrace.Timed("GainFadeKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, Fade>(GainFadeKernel));
            k.Junction = await KernelLoadTrace.Timed("JunctionKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, ArrayView<byte>, ArrayView<int>, Junction>(JunctionKernel));
            k.Append = await KernelLoadTrace.Timed("AppendRedundantKernel", a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<int>, ArrayView<byte>, int, int, int>(AppendRedundantKernel));
            return k;
        }
    }

    private static readonly ConditionalWeakTable<Accelerator, Task<SpeechKernels>> s_speechKernels = new();

    private static Task<SpeechKernels> GetSpeechKernelsAsync(Accelerator accelerator)
    {
        lock (s_speechKernels)
        {
            if (s_speechKernels.TryGetValue(accelerator, out var load) && !load.IsFaulted && !load.IsCanceled) return load;
            load = SpeechKernels.LoadAsync(accelerator);
            s_speechKernels.AddOrUpdate(accelerator, load);
            return load;
        }
    }

    private SpeechKernels? _speech;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, int, int>? _stereoWidthKernel;
    private SilkEncoderStages? _silk;
    private MemoryBuffer1D<int, Stride1D.Dense>? _widthMem;                                   // st->width_mem, then the width
    private MemoryBuffer1D<byte, Stride1D.Dense>? _redundant;
    private MemoryBuffer1D<int, Stride1D.Dense>? _ranges;                                     // the last frame's final range, then the redundant frame's

    // libopus OpusEncoder and silk_EncControlStruct state for these modes (st->..., st->silk_mode...)
    private int _prevMode, _prevChannels, _hpSmooth1 = SilkHpSmoothStart, _hpSmooth2 = HpSmoothStart, _prevHbGain = 32767;
    private bool _toMono, _silkBwSwitch, _allowBandwidthSwitch, _widebandWithoutFilter, _lbrrCoded, _opusCanSwitch, _silkResetPending = true;

    // A packet of this encoder may be SILK's or hybrid.
    private bool SpeechPossible => Mode != OpusEncoderMode.Celt && Application != OpusEncoderApplication.RestrictedLowDelay && !Lfe;

    private async Task EnsureSpeechAsync()
    {
        _speech ??= await GetSpeechKernelsAsync(_accelerator);
        if (_redundant != null) return;
        _redundant = _accelerator.Allocate1D<byte>(DummyAt + 4);
        _ranges = _accelerator.Allocate1D<int>(2);
    }

    // compute_stereo_width: every packet's part in it, for a later one may ask (ChooseModeAsync)
    private async Task MeasureWidthAsync(ArrayView<short> pcm, int frameSize)
    {
        _stereoWidthKernel ??= KernelLoadBatch.Keep(_accelerator, "OpusEncoder.StereoWidth", await KernelLoadTrace.Timed("StereoWidthKernel",
            _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, int, int>(StereoWidthKernel)));
        if (_widthMem == null)
        {
            _widthMem = _accelerator.Allocate1D<int>(6);
            _widthMem.MemSetToZero();
        }
        _stereoWidthKernel(1, pcm, _widthMem.View, frameSize, SampleRateHz / frameSize);
    }

    /// <summary><see cref="SilkEncoderStages.StageDone"/> of this encoder's SILK encoder, for tests.</summary>
    internal Action<SilkEncoderStages, string, int, int>? SilkStageDone { get; set; }

    private async Task<SilkEncoderStages> EnsureSilkAsync()
    {
        _silk ??= new SilkEncoderStages(_accelerator, SampleRateHz);
        _silk.StageDone = SilkStageDone is { } done ? (stage, block, channel) => done(_silk, stage, block, channel) : null;
        await _silk.EnsureKernelsAsync(_complexity, _lbrrCoded);
        if (_silkResetPending) _silk.Reset();
        _silkResetPending = false;
        return _silk;
    }

    // silk_InitEncoder, before the next SILK frame
    private void ResetSilk()
    {
        _silkResetPending = true;
        _hpSmooth1 = SilkHpSmoothStart;
    }

    private void ResetSpeech()
    {
        ResetSilk();
        _prevMode = _prevChannels = 0;
        _hpSmooth2 = HpSmoothStart;
        _prevHbGain = 32767;
        _silkBwSwitch = false;
        _widthMem?.MemSetToZero();
    }

    // The mode of a packet before a change of modes is looked at (opus_encode_native). The stereo width is read back only if the decision depends on it.
    private async Task<int> ChooseModeAsync(int frameSize, int frameRate, int maxDataBytes, int equivRate, int voiceEst)
    {
        if (!SpeechPossible || frameSize < SampleRateHz / 100) return ModeCelt;
        if (Mode == OpusEncoderMode.Silk) return ModeSilk;
        if (maxDataBytes < (frameRate > 50 ? 9000 : 6000) * frameSize / (SampleRateHz * 8)) return ModeCelt;
        if (InbandFec != OpusInbandFec.Off && _lossPercent > (128 - voiceEst) >> 4 && (InbandFec != OpusInbandFec.KeepMusic || voiceEst > 25)) return ModeSilk;
        if (SilkDtx && voiceEst > 100) return ModeSilk;
        int Threshold(int width)
        {
            int voice = CeltOps.MULT16_32_Q15(32767 - width, ModeVoiceMono) + CeltOps.MULT16_32_Q15(width, ModeVoiceStereo);
            int music = CeltOps.MULT16_32_Q15(32767 - width, ModeMusic) + CeltOps.MULT16_32_Q15(width, ModeMusic);
            int threshold = music + ((voiceEst * voiceEst * (voice - music)) >> 14);
            if (Application == OpusEncoderApplication.Voip) threshold += 8000;
            return threshold + (_prevMode == ModeCelt ? -4000 : _prevMode > 0 ? 4000 : 0);
        }
        int width = 0;
        if (ChannelCount == 2 && _forceChannels != 1 && equivRate < Threshold(0) && equivRate >= Threshold(32767) - 2)
            width = (await _widthMem!.View.SubView(5, 1).CopyToHostAsync())[0];
        return equivRate >= Threshold(width) ? ModeCelt : ModeSilk;
    }

    // decide_fec: whether this packet has redundant frames; a high loss may take bandwidth for them
    private bool DecideFec(int rate)
    {
        if (InbandFec == OpusInbandFec.Off || _lossPercent == 0 || _mode == ModeCelt) return false;
        for (int bandwidth = _bandwidth; ; bandwidth--)
        {
            int threshold = FecThresholds[bandwidth - BwNarrow] + (_lbrrCoded ? -1000 : 1000);
            threshold = SilkMacros.silk_SMULWB(threshold * (125 - Math.Min(_lossPercent, 25)), 655);                          // SILK_FIX_CONST(0.01, 16)
            if (rate > threshold)
            {
                _bandwidth = bandwidth;
                return true;
            }
            if (_lossPercent <= 5 || bandwidth == BwNarrow) return false;
        }
    }

    // compute_silk_rate_for_hybrid
    private static int SilkRateForHybrid(int rate, int bandwidth, bool frame20ms, bool vbr, bool fec, int channels)
    {
        rate /= channels;
        int entry = 1 + (frame20ms ? 1 : 0) + (fec ? 2 : 0), i = 1, silk;
        while (i < HybridRates.Length && HybridRates[i][0] <= rate) i++;
        var below = HybridRates[i - 1];
        if (i == HybridRates.Length) silk = below[entry] + (rate - below[0]) / 2;
        else silk = (below[entry] * (HybridRates[i][0] - rate) + HybridRates[i][entry] * (rate - below[0])) / (HybridRates[i][0] - below[0]);
        if (!vbr) silk += 100;                                                                // a small margin against overshoot
        if (bandwidth == BwSuperWide) silk += 300;
        silk *= channels;
        return channels == 2 && rate >= 12000 ? silk - 1000 : silk;
    }

    // compute_redundancy_bytes
    private static int RedundancyBytes(int maxDataBytes, int bitrate, int frameRate, int channels)
    {
        int baseBits = 40 * channels + 20;
        int bytes = 3 * (bitrate + baseBits * (200 - frameRate)) / 2 / 1600;
        int availableBits = maxDataBytes * 8 - 2 * baseBits;
        bytes = Math.Min(bytes, (availableBits * 240 / (240 + 48000 / frameRate) + baseBits) / 8);
        return bytes > 4 + 8 * channels ? Math.Min(RedundantBytes, bytes) : 0;
    }

    // What the energy mask of a surround sound takes from or gives to SILK's rate (opus_encode_frame_native)
    private async Task<int> MaskRateOffsetAsync(int silkRate)
    {
        var mask = await _celtWork.View.SubView(CeltEncoderGpu.WMask, CeltModeTables.NbEBands * ChannelCount).CopyToHostAsync();
        int end = _bandwidth == BwNarrow ? 13 : _bandwidth == BwMedium ? 15 : 17, rate = _bandwidth == BwNarrow ? 8000 : _bandwidth == BwMedium ? 12000 : 16000, sum = 0;
        for (int c = 0; c < ChannelCount; c++)
            for (int b = 0; b < end; b++)
            {
                int m = Math.Clamp(mask[CeltModeTables.NbEBands * c + b], -2048, 512);
                sum += m > 0 ? m >> 1 : m;
            }
        int depth = (short)((short)(sum / end * ChannelCount) + 205);                         // conservative by 0.2 dB
        int offset = Math.Max((rate * depth + 512) >> 10, -2 * silkRate / 3);
        return _bandwidth >= BwSuperWide ? 3 * offset / 5 : offset;
    }

    // The range coder's position alone: how many bits are used after a flag does not depend on the bytes so far.
    private struct SpeechCoder
    {
        public uint Rng;
        public int Bits;

        public readonly int Tell => Bits - (32 - BitOperations.LeadingZeroCount(Rng));

        public void Flag(bool set, int logp)
        {
            uint part = Rng >> logp;
            Rng = set ? part : Rng - part;
            while (Rng <= 1u << 23)
            {
                Rng <<= 8;
                Bits += 8;
            }
        }
    }

    // SILK's part of a frame: what the packet is to be, and what came of it
    private struct SpeechFrame
    {
        public bool Redundancy, CeltToSilk, Sent;
        public int RedundancyBytes, Prefill, SilkRate, HbGain, StereoWidthQ14, Bandwidth, Signal, OffsetQ10, Activity;
        public SpeechCoder Coder;
    }

    // opus_encode_frame_native, the SILK processing: the samples are in the frame's buffer behind the delay's
    private async Task<SpeechFrame> EncodeSpeechAsync(SpeechFrame f, int frameSize, int maxDataBytes, int bitrate, int totalBuffer, ArrayView<byte> slots, int slotAt, bool nonfinal)
    {
        int fs = SampleRateHz, ch = ChannelCount, frameRate = fs / frameSize;
        bool hybrid = _mode == ModeHybrid, frame20ms = fs == 50 * frameSize;
        int bytesTarget = Math.Min(maxDataBytes - f.RedundancyBytes, bitrate * frameSize / (fs * 8)) - 1;
        int totalRate = 8 * bytesTarget * frameRate;
        f.SilkRate = totalRate;
        if (hybrid)
        {
            f.SilkRate = SilkRateForHybrid(totalRate, f.Bandwidth, frame20ms, Vbr, _lbrrCoded, _streamChannels);
            // The upper bands fade where CELT gets few bits. (libopus takes CELT's rate modulo 65536 here, which makes a gain out of nothing above 50 kb/s; it is 1 there.)
            if (!HasEnergyMask) f.HbGain = (short)(32767 - (CeltFixed.celt_exp2(Math.Max(-32768, f.SilkRate - totalRate)) >> 1));
        }
        if (HasEnergyMask && Vbr) f.SilkRate += await MaskRateOffsetAsync(f.SilkRate);

        int desired = f.Bandwidth == BwNarrow ? 8000 : f.Bandwidth == BwMedium ? 12000 : 16000, most = 16000;
        if (!hybrid)
        {
            int effective = frameRate * maxDataBytes * 8;
            if (frameRate > 50) effective = effective * 2 / 3;
            if (effective < 8000) most = 12000;
            if (effective < 7000) most = 8000;
            desired = Math.Min(desired, most);
        }
        int maxBits = (maxDataBytes - 1) * 8;
        if (f.Redundancy && f.RedundancyBytes >= 2) maxBits -= f.RedundancyBytes * 8 + 1 + (hybrid ? 20 : 0);
        if (hybrid && !Vbr)
        {
            // SILK may take a quarter of what is not its own
            int other = (short)Math.Max(0, maxBits - f.SilkRate * frameSize / fs);
            maxBits = Math.Max(0, maxBits - other * 3 / 4);
        }
        else if (hybrid)
            maxBits = SilkRateForHybrid(maxBits * fs / frameSize, f.Bandwidth, frame20ms, Vbr, _lbrrCoded, _streamChannels) * frameSize / fs;

        var silk = await EnsureSilkAsync();
        var call = new SilkEncoderStages.Call
        {
            PcmAt = totalBuffer * ch, Samples = frameSize, ChannelsApi = ch, ChannelsInternal = _streamChannels, MaxRate = most, MinRate = hybrid ? 16000 : 8000, DesiredRate = desired,
            BitRate = f.SilkRate, LossPercent = _lossPercent, Complexity = _complexity, MaxBits = maxBits, OutAt = slotAt, Storage = maxDataBytes - 1, LbrrCoded = _lbrrCoded, Dtx = SilkDtx,
            Activity = f.Activity,
            Cbr = !Vbr && !hybrid, ToMono = _toMono, OpusCanSwitch = _opusCanSwitch, ReducedDependency = PredictionDisabled,
        };
        if (f.Prefill != 0)
        {
            // SILK starts with the 10 ms before this frame; what the redundant CELT frame does not cover is silent, with a ramp so that nothing clicks
            int from = ch * (_encoderBuffer - _delayCompensation - fs / 400);
            _speech!.GainFade(from + ch * fs / 400, _delay.View, _window.View, new Fade { From = from, Channels = ch, G2 = 32767, Overlap = fs / 400, Inc = 48000 / fs });
            var before = call;
            before.Prefill = f.Prefill;
            before.PcmAt = 0;
            before.Samples = _encoderBuffer;
            silk.Encode(before, _delay.View, slots);
            call.OpusCanSwitch = false;
        }
        silk.Encode(call, _pcmBuf.View, slots);

        var info = await silk.ReadInfoAsync();
        int Get(SilkEncoderGpu.Info at) => info[(int)at];
        _hpSmooth1 = Get(SilkEncoderGpu.Info.HpSmoothQ15);
        _allowBandwidthSwitch = Get(SilkEncoderGpu.Info.AllowBandwidthSwitch) != 0;
        _widebandWithoutFilter = Get(SilkEncoderGpu.Info.WidebandWithoutFilter) != 0;
        _opusCanSwitch = Get(SilkEncoderGpu.Info.SwitchReady) != 0 && !nonfinal;
        f.StereoWidthQ14 = Get(SilkEncoderGpu.Info.StereoWidthQ14);
        f.Signal = Get(SilkEncoderGpu.Info.SignalType);
        f.OffsetQ10 = Get(SilkEncoderGpu.Info.OffsetQ10);
        f.Coder = new SpeechCoder { Rng = (uint)Get(SilkEncoderGpu.Info.Rng), Bits = Get(SilkEncoderGpu.Info.BitsTotal) };
        f.Sent = Get(SilkEncoderGpu.Info.Bytes) != 0;
        if (!hybrid) f.Bandwidth = Get(SilkEncoderGpu.Info.InternalRate) switch { 8000 => BwNarrow, 12000 => BwMedium, _ => BwWide };
        if (f.Sent && _opusCanSwitch)
        {
            // SILK's rate changes with the next packet: a redundant frame at the end of this one covers it
            f.RedundancyBytes = RedundancyBytes(maxDataBytes, bitrate, frameRate, _streamChannels);
            f.Redundancy = f.RedundancyBytes != 0;
            f.CeltToSilk = false;
            _silkBwSwitch = true;
        }
        return f;
    }

    // ---- kernels ----

    /// <summary>A change of the gain over a frame's start (public for the kernel loaders).</summary>
    public struct Fade
    {
        /// <summary>Samples before From are silenced; the gain goes from G1 to G2 (Q15) within Overlap samples of a channel after it and stays there. Inc: the window's step.</summary>
        public int From, Channels, G1, G2, Overlap, Inc;
    }

    /// <summary>What <see cref="JunctionKernel"/> makes of SILK's part (public for the kernel loaders).</summary>
    public struct Junction
    {
        /// <summary>1: CELT goes on behind SILK. Flags = 1: there is room to say whether there is a redundant frame. Busted = 1: SILK has more bits than the packet.</summary>
        public int Hybrid, Flags, Busted;
        /// <summary>1: a redundant frame of RedundancyBytes bytes, for a change from CELT to SILK or (CeltToSilk = 0) to CELT.</summary>
        public int Redundancy, CeltToSilk, RedundancyBytes;
        /// <summary>The frame's place in the byte view, its room, and its number.</summary>
        public int OutAt, Storage, Frame;
    }

    // compute_stereo_width; mem: XX, XY, YY, smoothed_width, max_follower and the result (Q15). An integer has room for the sums of 120 ms.
    private static void StereoWidthKernel(Index1D _, ArrayView<short> pcm, ArrayView<int> mem, int frameSize, int frameRate)
    {
        int alpha = 32767 - 25 * 32767 / (frameRate > 50 ? frameRate : 50);
        int xx = 0, xy = 0, yy = 0;
        for (int i = 0; i < frameSize - 3; i += 4)
        {
            int pxx = 0, pxy = 0, pyy = 0;
            for (int k = 0; k < 4; k++)
            {
                int x = pcm[2 * (i + k)], y = pcm[2 * (i + k) + 1];
                pxx += (x * x) >> 2;
                pxy += (x * y) >> 2;
                pyy += (y * y) >> 2;
            }
            xx += pxx >> 10;
            xy += pxy >> 10;
            yy += pyy >> 10;
        }
        int XX = CeltOps.IMAX(0, mem[0] + CeltOps.MULT16_32_Q15(alpha, xx - mem[0]));
        int XY = CeltOps.IMAX(0, mem[1] + CeltOps.MULT16_32_Q15(alpha, xy - mem[1]));
        int YY = CeltOps.IMAX(0, mem[2] + CeltOps.MULT16_32_Q15(alpha, yy - mem[2]));
        int smoothed = mem[3], follower = mem[4];
        if (CeltOps.IMAX(XX, YY) > 210)                                                       // QCONST16(8e-4f, 18)
        {
            int sqrtX = CeltFixed.celt_sqrt(XX), sqrtY = CeltFixed.celt_sqrt(YY);
            int rootX = CeltFixed.celt_sqrt(sqrtX), rootY = CeltFixed.celt_sqrt(sqrtY);
            XY = CeltOps.IMIN(XY, sqrtX * sqrtY);                                             // Cauchy-Schwarz has to hold
            int corr = CeltOps.frac_div32(XY, 1 + sqrtX * sqrtY) >> 16;
            int loudness = 32767 * CeltOps.ABS32(rootX - rootY) / (1 + rootX + rootY);
            int width = CeltOps.MULT16_16_Q15(CeltFixed.celt_sqrt((1 << 30) - corr * corr), loudness);
            smoothed += (width - smoothed) / frameRate;
            follower = CeltOps.IMAX(follower - 655 / frameRate, smoothed);                    // QCONST16(.02f, 15)
        }
        mem[0] = XX;
        mem[1] = XY;
        mem[2] = YY;
        mem[3] = smoothed;
        mem[4] = follower;
        mem[5] = CeltOps.IMIN(32767, 20 * follower);
    }

    // gain_fade in place, one thread a sample
    private static void GainFadeKernel(Index1D index, ArrayView<short> pcm, ArrayView<short> window, Fade f)
    {
        int i = index;
        if (i < f.From)
        {
            pcm[i] = 0;
            return;
        }
        int k = (i - f.From) / f.Channels, g = f.G2;
        if (k < f.Overlap)
        {
            int w = window[k * f.Inc];
            w = (w * w) >> 15;
            g = (w * f.G2 + (32767 - w) * f.G1) >> 15;
        }
        pcm[i] = (short)((g * pcm[i]) >> 15);
    }

    // Behind SILK's bits: whether there is a redundant frame. Then SILK's packet ends here, or CELT gets the range coder (in its CTL view, which the host has just filled).
    private static void JunctionKernel(Index1D _, ArrayView<int> silkWork, ArrayView<int> celtCtl, ArrayView<byte> output, ArrayView<int> lengths, Junction j)
    {
        if (j.Busted != 0)
        {
            output[j.OutAt] = 0;                                                              // a decoder takes the frame as lost
            lengths[j.Frame] = 1;
        }
        else
        {
            var enc = SilkEncoderGpu.LoadEnc(silkWork, SilkEncoderGpu.RangeCoderAt);
            uint storage = (uint)j.Storage;
            if (j.Flags != 0)
            {
                if (j.Hybrid != 0) OpusRangeEncoderGpu.EncodeBitLogP(ref enc, output, j.OutAt, storage, j.Redundancy, 12);
                if (j.Redundancy != 0)
                {
                    OpusRangeEncoderGpu.EncodeBitLogP(ref enc, output, j.OutAt, storage, j.CeltToSilk, 1);
                    if (j.Hybrid != 0) OpusRangeEncoderGpu.EncodeUint(ref enc, output, j.OutAt, storage, (uint)(j.RedundancyBytes - 2), 256);
                }
            }
            if (j.Hybrid != 0) SilkEncoderGpu.SaveEnc(celtCtl, (int)CeltEncoderGpu.Ctl.RangeCoder, ref enc);
            else
            {
                int bytes = (OpusRangeEncoderGpu.Tell(ref enc) + 7) >> 3;
                OpusRangeEncoderGpu.Done(ref enc, output, j.OutAt, storage);
                SilkEncoderGpu.SaveEnc(silkWork, SilkEncoderGpu.RangeCoderAt, ref enc);
                if (j.Redundancy == 0)
                    while (bytes > 2 && output[j.OutAt + bytes - 1] == 0) bytes--;            // a decoder reads zeros behind the end
                lengths[j.Frame] = bytes;
            }
        }
    }

    // The redundant frame goes right behind the others' bytes.
    private static void AppendRedundantKernel(Index1D _, ArrayView<byte> output, ArrayView<int> lengths, ArrayView<byte> redundant, int outAt, int frame, int bytes)
    {
        int at = outAt + lengths[frame];
        for (int i = 0; i < bytes; i++) output[at + i] = redundant[i];
        lengths[frame] += bytes;
    }
}

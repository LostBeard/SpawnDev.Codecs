// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// What the Opus layer makes of the tonality analysis (libopus src/opus_encoder.c, complexity 10): voice or music for the choice of the coder, the bandwidth the sound really has, whether
// a frame has anything in it (which also stops CELT frames with DTX), and what CELT gets told.

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Analysis;
using SpawnDev.Codecs.Audio.Opus.Celt;
using static SpawnDev.Codecs.Audio.Opus.SoftFloat;

namespace SpawnDev.Codecs.Audio.Opus;

public sealed partial class OpusEncoderGpu
{
    // 200 ms without anything before frames are left out, then at most 400 ms of them in a row; in half milliseconds
    private const int QuietBeforeDtx = 10 * 20 * 2, LongestDtx = 20 * 20 * 2;

    private TonalityAnalysis? _analysis;
    private (int Read, int Part) _packetStart;                                 // where the packet's first frame is in the analysis
    private TonalityInfo _sound, _celtSound;                                   // of the packet, or of the frame when it has several; what CELT knows of it
    private bool _silent;                                                      // the packet is all zeroes (known at complexity 10 only)
    private int _voiceRatio = -1;                                              // st->voice_ratio
    private int _detectedBandwidth, _quietTime, _peakEnergy;                   // st->detected_bandwidth, nb_no_activity_ms_Q1, peak_signal_energy
    private int? _packetEnergy;

    /// <summary>The input that the analysis listens to, if it is not the coded one: libopus takes an ambisonic stream's from before the matrix.</summary>
    internal readonly record struct HeardInput(ArrayView<short> Pcm, int Stride, int First, int Second);

    /// <summary>20 ms or less of the input, for the analysis (public for the kernel loaders). Times in samples at 24 kHz.</summary>
    public struct HeardPart
    {
        /// <summary>The channels to add up (the same twice: only that one), of Stride in the pcm view, and the rate.</summary>
        public int First, Second, Stride, Rate;
        /// <summary>From where on in the packet, how many samples, and how many are in the buffer already.</summary>
        public int Offset, Length, Filled;
        /// <summary>1: the buffer gets full, and a step follows.</summary>
        public int Full;
    }

    private async Task AnalyseAsync(ArrayView<short> pcm, int frameSize, HeardInput? heard)
    {
        _sound = default;
        _silent = false;
        _detectedBandwidth = 0;
        _packetEnergy = null;
        if (_complexity < 10 || SampleRateHz < 16000)
        {
            _analysis?.Reset();
            _voiceRatio = -1;
            return;
        }
        _analysis ??= await TonalityAnalysis.CreateAsync(_accelerator, _celtMode, SampleRateHz, ChannelCount);
        _packetStart = _analysis.Position;
        var (loudest, energy) = await _analysis.AddAsync(pcm, frameSize, Math.Min(16, _lsbDepth), heard ?? new HeardInput(pcm, ChannelCount, 0, ChannelCount - 1));
        _packetEnergy = energy;
        _sound = _analysis.Next(frameSize);
        _silent = loudest == 0;
        if (!_silent)
        {
            if (_sound.Speech > .1f) _peakEnergy = Math.Max(CeltOps.MULT16_32_Q15(32735, _peakEnergy), energy);   // QCONST16(0.999f, 15)
            _voiceRatio = -1;
        }
        if (!_sound.Valid) return;
        if (Signal == OpusEncoderSignal.Auto)
        {
            var music = _prevMode == 0 ? _sound.Music : _prevMode == ModeCelt ? _sound.MusicMax : _sound.MusicMin;
            _voiceRatio = ((200f * (1f - music)).Truncated() + 1) >> 1;          // percent, rounded
        }
        _detectedBandwidth = _sound.Bandwidth switch { <= 12 => BwNarrow, <= 14 => BwMedium, <= 16 => BwWide, <= 18 => BwSuperWide, _ => BwFull };
    }

    // voice_est: how sure it is that this is speech, of 127
    private int VoiceEstimate() => Signal == OpusEncoderSignal.Voice ? 127 : Signal == OpusEncoderSignal.Music ? 0
        : _voiceRatio >= 0 ? Math.Min(_voiceRatio * 327 >> 8, Application == OpusEncoderApplication.Audio ? 115 : 127)
        : Application == OpusEncoderApplication.Voip ? 115 : 48;

    // The generalized DTX goes by the analysis; without one SILK's own does
    private bool SilkDtx => Dtx && !(_sound.Valid || _silent);

    // No more bandwidth than the sound has, unless there are bits enough not to rely on that
    private void LimitToDetectedBandwidth(int equivRate)
    {
        if (_detectedBandwidth == 0 || Bandwidth != null) return;
        int least = equivRate <= 18000 * _streamChannels && _mode == ModeCelt ? BwNarrow
            : equivRate <= 24000 * _streamChannels && _mode == ModeCelt ? BwMedium
            : equivRate <= 30000 * _streamChannels ? BwWide
            : equivRate <= 44000 * _streamChannels ? BwSuperWide : BwFull;
        _detectedBandwidth = Math.Max(_detectedBandwidth, least);
        _bandwidth = Math.Min(_bandwidth, _detectedBandwidth);
    }

    // Whether a frame has something in it: 1, 0, or -1 without an analysis. Noise counts if it is not far below the loudest there was.
    private async Task<int> ActivityAsync(ArrayView<short> pcm, int frameSize)
    {
        if (_silent) return 0;
        if (!_sound.Valid) return -1;
        if (_sound.Speech >= .1f) return 1;
        int noise = _packetEnergy ?? (await _analysis!.FrameEnergyAsync(pcm, frameSize)).Energy;
        return From(_peakEnergy) < 316.23f * From(noise) ? 1 : 0;
    }

    // decide_dtx_mode: this frame is not sent
    private bool LeaveOut(int activity, int halfMilliseconds)
    {
        if (!Dtx || !(_sound.Valid || _silent) || activity != 0)
        {
            _quietTime = 0;
            return false;
        }
        _quietTime += halfMilliseconds;
        if (_quietTime <= QuietBeforeDtx) return false;
        if (_quietTime <= QuietBeforeDtx + LongestDtx) return true;
        _quietTime = QuietBeforeDtx;
        return false;
    }

    private void ResetAnalysis()
    {
        _analysis?.Reset();
        _celtSound = default;
        _detectedBandwidth = _quietTime = _peakEnergy = 0;
    }

    // CELT_SET_ANALYSIS; what depends on nothing else is worked out here
    private void TellCelt(int[] ctl)
    {
        void Set(CeltEncoderGpu.Ctl at, int value) => ctl[(int)at] = value;
        Set(CeltEncoderGpu.Ctl.Analysis, _celtSound.Valid ? 1 : 0);
        if (!_celtSound.Valid) return;
        Set(CeltEncoderGpu.Ctl.PitchRatio, _celtSound.MaxPitchRatio.Bits);
        Set(CeltEncoderGpu.Ctl.Tonal, (Max(0f, _celtSound.Tonality - .15f) - .12f).Bits);
        Set(CeltEncoderGpu.Ctl.PitchCounts, _celtSound.Tonality >= .3f ? 1 : 0);                                     // libopus: > .3, a double just below .3f
        Set(CeltEncoderGpu.Ctl.Idle, (_celtSound.Activity < .4f ? .4f - _celtSound.Activity : (SoftFloat)0f).Bits);
        Set(CeltEncoderGpu.Ctl.TonalTrim, Math.Clamp((512f * (_celtSound.TonalitySlope + .05f)).Truncated(), -512, 512));
        Set(CeltEncoderGpu.Ctl.SignalBandwidth, _celtSound.Bandwidth);
        _celtSound.LeakBoost.CopyTo(ctl, (int)CeltEncoderGpu.Ctl.LeakBoost);
    }
}

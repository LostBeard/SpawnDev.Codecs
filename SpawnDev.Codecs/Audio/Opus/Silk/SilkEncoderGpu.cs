// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// The SILK encoder on the accelerator: libopus 1.5.2 silk_Encode (fixed point, silk/enc_API.c and what it calls) as one thread a call. All of the encoder's state
// (silk_encoder, both channels) is in an int view that stays on the accelerator, the values of a call and its scratch in another, the tables in a third
// (SilkEncoderTab). The host only says which stages run: a packet's length fixes how many frames it has, and every decision about them (bandwidth, voice
// activity, whether the side channel is coded, the gains' loop) is made in the kernels. What the Opus layer has to know comes back in Info.
//
// This file: the layout of the views and the packet's start and end. The stages of a frame are in the other SilkEncoderGpu files, in the reference's order:
// Input (resampling, earlier frames' redundancy, stereo, voice activity), Pitch, Shape, Predict, Filter, Quantize; Symbols has what they write.
//
// Left out because the Opus layer never asks for it: input that does not make whole frames (inputBufIx), rates of 32 and 44.1 kHz, a change of the input rate.
//
// Upstream Copyright (c) 2006-2011 Skype Limited. BSD 3-Clause. See NOTICE.md.

using ILGPU;
using SpawnDev.Codecs.Audio.Opus.Celt;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkFixed;
using T = SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderTab;

namespace SpawnDev.Codecs.Audio.Opus.Silk;

/// <summary>The SILK encoder's kernels (libopus silk_Encode).</summary>
internal static partial class SilkEncoderGpu
{
    /// <summary>What a call of silk_Encode gets (silk_EncControlStruct and the arguments), as ints.</summary>
    public enum Ctl
    {
        /// <summary>First int16 of the call's interleaved input in the pcm view.</summary>
        PcmAt,
        /// <summary>0, 1 (start over with these 10 ms) or 2 (the same, but the filter of a change of bandwidth goes on).</summary>
        Prefill,
        /// <summary>-1: SILK decides about voice activity itself; 0: there is none.</summary>
        Activity,
        ApiRate, ChannelsApi, ChannelsInternal, MaxRate, MinRate, DesiredRate, PayloadMs, BitRate, LossPercent, Complexity, LbrrCoded, Dtx, Cbr, MaxBits, ToMono,
        OpusCanSwitch, ReducedDependency,
        /// <summary>Where the packet's bytes go in the byte view, and how many there may be.</summary>
        OutAt, Storage,
        /// <summary>Ints in the view.</summary>
        Count
    }

    /// <summary>What the Opus layer gets to know after a call, at the start of the work view.</summary>
    public enum Info
    {
        /// <summary>Bytes so far (silk_Encode's nBytesOut); 0: nothing to send (DTX).</summary>
        Bytes, InternalRate, AllowBandwidthSwitch, WidebandWithoutFilter, SwitchReady, StereoWidthQ14, HpSmoothQ15, SignalType, OffsetQ10,
        /// <summary>The range coder's range and bits: how much of the packet is used.</summary>
        Rng, BitsTotal, Count
    }

    private const int NoActivity = 0, Unvoiced = 1, Voiced = 2;                               // TYPE_*
    private const int CodeIndependently = 0, CodeIndependentlyNoLtpScaling = 1, CodeConditionally = 2;
    internal const int MaxFrame = 320, MaxSubframe = 80, MaxLpc = 16, MaxShapeOrder = 24;

    // ---- the state view: silk_encoder's own fields, then two channels ----
    internal const int EBitsUsedLbrr = 0, EBitsExceeded = 1, EChannelsApi = 2, EChannelsInternal = 3, EPrevChannelsInternal = 4, ETimeSinceSwitch = 5, EAllowSwitch = 6,
        EPrevOnlyMiddle = 7,
        // stereo_enc_state
        EPredPrev = 8, EMidTail = 10, ESideTail = 12, EMidSideAmp = 14, ESmoothWidth = 18, EWidthPrev = 19, ESilentSide = 20, EPredIx = 21, EMidOnly = 39,
        // a resampler for the moment of a change of the rate
        EResampler = 48, EInts = EResampler + RsInts;

    // silk_resampler_state_struct: the filters, then the configuration
    private const int RsIir = 0, RsFir = 6, RsDelayBuf = 42, RsFunction = 90, RsBatch = 91, RsInvRatio = 92, RsOrder = 93, RsFracs = 94, RsFsIn = 95, RsFsOut = 96,
        RsDelay = 97, RsCoefs = 98, RsInts = 100;

    // SideInfoIndices
    internal const int IxGains = 0, IxLtp = 4, IxNlsf = 8, IxLag = 25, IxContour = 26, IxSignal = 27, IxOffset = 28, IxInterp = 29, IxPer = 30, IxLtpScale = 31,
        IxSeed = 32, IxInts = 36;

    // silk_nsq_state
    internal const int NXq = 0, NShp = NXq + 2 * MaxFrame, NLpc = NShp + 2 * MaxFrame, NAr = NLpc + MaxSubframe + MaxLpc, NLfAr = NAr + MaxShapeOrder, NDiff = NLfAr + 1,
        NLagPrev = NDiff + 1, NLtpIdx = NLagPrev + 1, NShpIdx = NLtpIdx + 1, NSeed = NShpIdx + 1, NPrevGain = NSeed + 1, NRewhite = NPrevGain + 1, NInts = NRewhite + 1;

    // silk_VAD_state, at CVad
    internal const int VaAna = 0, VaXnrg = 6, VaRatio = 10, VaHp = 14, VaNl = 15, VaInvNl = 19, VaBias = 23, VaCounter = 27;

    // silk_encoder_state_FIX
    internal const int CHpSmooth = 0, CLpState = 1, CLpFrame = 3, CLpMode = 4, CLpSavedFs = 5, CVad = 8, CSpeechActivity = 36, CLbrrPrevGain = 37, CPrevSignal = 38,
        CPrevLag = 39, CPitchWin = 40, CMaxLag = 41, CPrevApiRate = 42, CFs = 43, CNbSubfr = 44, CFrame = 45, CSubfr = 46, CLtpMem = 47, CLaPitch = 48, CLaShape = 49,
        CShapeWin = 50, CPacketMs = 51, CLossPercent = 52, CFrameCounter = 53, CStates = 54, CInterpolate = 55, CShapeOrder = 56, CLpcOrder = 57, CPitchComplexity = 58,
        CPitchOrder = 59, CPitchThreshold = 60, CSumLogGain = 61, CSurvivors = 62, CFirstFrame = 63, CWarping = 64, CPrefill = 65, CQuality = 66, CTilt = 70, CSnr = 71,
        CVadFlags = 72, CLbrrFlag = 75, CLbrrFlags = 76, CFramesPerPacket = 79, CFramesEncoded = 80, CEcPrevSignal = 81, CEcPrevLag = 82, CInDtx = 83, CNoSpeech = 84,
        CLbrrEnabled = 85, CLbrrGainIncrease = 86, CLtpCorr = 87,
        // silk_shape_state_FIX
        CLastGain = 88, CHarmSmooth = 89, CTiltSmooth = 90,
        CPrevNlsf = 96, CIndices = CPrevNlsf + MaxLpc, CIndicesLbrr = CIndices + IxInts, CResampler = CIndicesLbrr + 3 * IxInts, CInput = CResampler + RsInts,
        CXBuf = CInput + MaxFrame + 2, CPulses = CXBuf + 2 * MaxFrame + MaxSubframe, CPulsesLbrr = CPulses + MaxFrame, CNsq = CPulsesLbrr + 3 * MaxFrame, CInts = CNsq + NInts;

    /// <summary>Ints of the state view; zeroes and <see cref="ResetKernel"/> make a new encoder.</summary>
    public const int StateInts = EInts + 2 * CInts;

    // ---- the work view ----
    internal const int VMaxBits = 0, VSwitchReady = 1, VLbrrDone = 2, VLbrrBits = 3, VTargetRate = 4, VRates = 5, VBytes = 7, VActive = 8, VChannelMaxBits = 9, VChannelCbr = 10,
        VCond = 11, VPacketCbr = 12;                                                          // a packet of a constant rate has frames that are not: VChannelCbr
    // silk_encoder_control_FIX, at WCtrl
    internal const int KGains = 0, KPred = 4, KLtp = KPred + 2 * MaxLpc, KLtpScale = KLtp + 20, KPitch = KLtpScale + 1, KAr = KPitch + 4, KLf = KAr + 4 * MaxShapeOrder,
        KTilt = KLf + 4, KHarm = KTilt + 4, KLambda = KHarm + 4, KInputQuality = KLambda + 1, KCodingQuality = KInputQuality + 1, KPredGain = KCodingQuality + 1,
        KLtpGain = KPredGain + 1, KResNrg = KLtpGain + 1, KResNrgQ = KResNrg + 4, KGainsUnq = KResNrgQ + 4, KLastGainPrev = KGainsUnq + 4, KInts = KLastGainPrev + 1;
    internal const int WEnc = 16, WVars = 32, WCtrl = 48, WResPitch = WCtrl + KInts, WNsq = WResPitch + 2 * MaxFrame + 32, WNsqLower = WNsq + NInts, WBytes = WNsqLower + NInts,
        WScr = WBytes + 1280;
    /// <summary>Ints of the work view: nothing in it lasts from one call to the next.</summary>
    public const int WorkInts = WScr + 8192;

    /// <summary>First int of a channel's state.</summary>
    internal static int Channel(int n) => EInts + n * CInts;

    // the range coder in the work view: the packet's own at WEnc, and one that the search for the gains goes back to
    internal static void SaveEnc(ArrayView<int> w, int at, ref OpusRangeEncoderGpuState e)
    {
        w[at] = (int)e.Offs; w[at + 1] = (int)e.EndOffs; w[at + 2] = (int)e.EndWindow; w[at + 3] = e.NEndBits; w[at + 4] = e.NBitsTotal;
        w[at + 5] = (int)e.Rng; w[at + 6] = (int)e.Val; w[at + 7] = (int)e.Ext; w[at + 8] = e.Rem; w[at + 9] = e.Error;
    }

    internal static OpusRangeEncoderGpuState LoadEnc(ArrayView<int> w, int at)
    {
        var e = OpusRangeEncoderGpu.Init();
        e.Offs = (uint)w[at]; e.EndOffs = (uint)w[at + 1]; e.EndWindow = (uint)w[at + 2]; e.NEndBits = w[at + 3]; e.NBitsTotal = w[at + 4];
        e.Rng = (uint)w[at + 5]; e.Val = (uint)w[at + 6]; e.Ext = (uint)w[at + 7]; e.Rem = w[at + 8]; e.Error = w[at + 9];
        return e;
    }

    /// <summary>The range coder's state after SILK in the work view (ten ints), for the CELT half of a hybrid frame.</summary>
    public const int RangeCoderAt = WEnc;

    // ---- a new encoder ----

    /// <summary>silk_InitEncoder, on a state view of any contents.</summary>
    public static void ResetKernel(Index1D i, ArrayView<int> st)
    {
        for (int k = 0; k < EInts; k++) st[k] = 0;
        for (int n = 0; n < 2; n++) InitChannel(st, Channel(n));
        st[EChannelsApi] = 1;
        st[EChannelsInternal] = 1;
    }

    // silk_init_encoder with silk_VAD_Init
    private static void InitChannel(ArrayView<int> st, int c)
    {
        for (int k = 0; k < CInts; k++) st[c + k] = 0;
        st[c + CHpSmooth] = (LIN2LOG(60 << 16) - (16 << 7)) << 8;                             // VARIABLE_HP_MIN_CUTOFF_HZ
        st[c + CFirstFrame] = 1;
        for (int b = 0; b < 4; b++)
        {
            int bias = IMAX(50 / (b + 1), 1);
            st[c + CVad + VaBias + b] = bias;
            st[c + CVad + VaNl + b] = 100 * bias;
            st[c + CVad + VaInvNl + b] = int.MaxValue / (100 * bias);
            st[c + CVad + VaRatio + b] = 100 * 256;
        }
        st[c + CVad + VaCounter] = 15;
    }

    // ---- the packet's start ----

    /// <summary>silk_Encode up to its loop over the frames: the encoder is set up for the packet (silk_control_encoder), and the range coder starts.</summary>
    public static void StartKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<int> tab)
    {
        int c0 = Channel(0), c1 = Channel(1);
        int prefill = ctl[(int)Ctl.Prefill], channelsApi = ctl[(int)Ctl.ChannelsApi], channels = ctl[(int)Ctl.ChannelsInternal];
        int payload = ctl[(int)Ctl.PayloadMs], complexity = ctl[(int)Ctl.Complexity];
        for (int k = 0; k < 16; k++) w[WVars + k] = 0;
        w[WVars + VMaxBits] = ctl[(int)Ctl.MaxBits];
        w[WVars + VPacketCbr] = ctl[(int)Ctl.Cbr];
        if (ctl[(int)Ctl.ReducedDependency] != 0)
        {
            st[c0 + CFirstFrame] = 1;
            st[c1 + CFirstFrame] = 1;
        }
        st[c0 + CFramesEncoded] = 0;
        st[c1 + CFramesEncoded] = 0;

        bool sideStarts = channels > st[EChannelsInternal];
        bool transition = payload != st[c0 + CPacketMs] || st[EChannelsInternal] != channels;
        int saved0 = st[c0 + CLpState], saved1 = st[c0 + CLpState + 1], savedFrame = st[c0 + CLpFrame], savedMode = st[c0 + CLpMode], savedFs = st[c0 + CFs];
        for (int n = 0; n < 2; n++)
        {
            // mono to stereo: the side channel starts over; a prefill starts every channel over
            if (n == 1 && sideStarts || prefill != 0 && n < channels) InitChannel(st, Channel(n));
        }
        if (sideStarts)
        {
            for (int k = 0; k < 2; k++)
            {
                st[EPredPrev + k] = 0;
                st[ESideTail + k] = 0;
                st[EMidSideAmp + 2 * k] = 0;
                st[EMidSideAmp + 2 * k + 1] = 1;
            }
            st[EWidthPrev] = 0;
            st[ESmoothWidth] = 1 << 14;
            if (st[EChannelsApi] == 2 && prefill == 0)                                        // a prefill has started the resamplers over
                for (int k = 0; k < RsInts; k++) st[c1 + CResampler + k] = st[c0 + CResampler + k];
        }
        st[EChannelsApi] = channelsApi;
        st[EChannelsInternal] = channels;
        if (prefill != 0)
        {
            payload = 10;
            complexity = 0;
            for (int n = 0; n < channels; n++)
            {
                int c = Channel(n);
                st[c + CPrefill] = 1;
                if (prefill == 2)
                {
                    st[c + CLpState] = saved0;
                    st[c + CLpState + 1] = saved1;
                    st[c + CLpFrame] = savedFrame;
                    st[c + CLpMode] = savedMode;
                    st[c + CLpSavedFs] = savedFs;
                }
            }
        }
        for (int n = 0; n < channels; n++)
        {
            int c = Channel(n);
            int fs = ControlBandwidth(ctl, st, c, w, payload);
            if (n == 1) fs = st[c0 + CFs];
            SetupResampler(st, c, w, tab, ctl[(int)Ctl.ApiRate], fs);
            SetupRate(st, c, fs, payload);
            SetupComplexity(st, c, complexity);
            // silk_setup_LBRR
            int loss = ctl[(int)Ctl.LossPercent], before = st[c + CLbrrEnabled];
            st[c + CLossPercent] = loss;
            st[c + CLbrrEnabled] = ctl[(int)Ctl.LbrrCoded];
            if (st[c + CLbrrEnabled] != 0) st[c + CLbrrGainIncrease] = before == 0 ? 7 : IMAX(7 - SMULWB(loss, 13107), 3);   // SILK_FIX_CONST(0.2, 16)
            if (st[c + CFirstFrame] != 0 || transition)
                for (int k = 0; k < st[c0 + CFramesPerPacket]; k++) st[c + CLbrrFlags + k] = 0;
            st[c + CInDtx] = ctl[(int)Ctl.Dtx];
        }
        if (prefill == 0)
        {
            var enc = OpusRangeEncoderGpu.Init();
            SaveEnc(w, WEnc, ref enc);
        }
    }

    // silk_control_audio_bandwidth: SILK's rate in kHz for this packet. To change it takes the Opus layer's permission or a pause; until then a low pass filter
    // moves slowly to where the new bandwidth will be.
    private static int ControlBandwidth(ArrayView<int> ctl, ArrayView<int> st, int c, ArrayView<int> w, int payload)
    {
        int api = ctl[(int)Ctl.ApiRate], max = ctl[(int)Ctl.MaxRate], min = ctl[(int)Ctl.MinRate], desired = ctl[(int)Ctl.DesiredRate], canSwitch = ctl[(int)Ctl.OpusCanSwitch];
        int orig = st[c + CFs];
        if (orig == 0) orig = st[c + CLpSavedFs];
        int hz = orig * 1000;
        if (hz == 0) return IMIN(desired, api) / 1000;
        if (hz > api || hz > max || hz < min) return IMAX(IMIN(api, max), min) / 1000;
        if (st[c + CLpFrame] >= 256) st[c + CLpMode] = 0;                                     // TRANSITION_FRAMES
        if (st[EAllowSwitch] == 0 && canSwitch == 0) return orig;
        bool ready = false;
        int fs = orig;
        if (hz > desired)
        {
            if (st[c + CLpMode] == 0)
            {
                st[c + CLpFrame] = 256;
                st[c + CLpState] = 0;
                st[c + CLpState + 1] = 0;
            }
            if (canSwitch != 0)
            {
                st[c + CLpMode] = 0;
                fs = orig == 16 ? 12 : 8;
            }
            else if (st[c + CLpFrame] <= 0) ready = true;
            else st[c + CLpMode] = -2;
        }
        else if (hz < desired)
        {
            if (canSwitch != 0)
            {
                fs = orig == 8 ? 12 : 16;
                st[c + CLpFrame] = 0;
                st[c + CLpState] = 0;
                st[c + CLpState + 1] = 0;
                st[c + CLpMode] = 1;
            }
            else if (st[c + CLpMode] == 0) ready = true;
            else st[c + CLpMode] = 1;
        }
        else if (st[c + CLpMode] < 0) st[c + CLpMode] = 1;
        if (ready)
        {
            w[WVars + VSwitchReady] = 1;
            w[WVars + VMaxBits] -= w[WVars + VMaxBits] * 5 / (payload + 5);
        }
        return fs;
    }

    // silk_setup_resamplers: a new rate takes the last samples along, over the input's rate and back
    private static void SetupResampler(ArrayView<int> st, int c, ArrayView<int> w, ArrayView<int> tab, int api, int fs)
    {
        int old = st[c + CFs];
        if (old != fs || st[c + CPrevApiRate] != api)
        {
            int ms = st[c + CNbSubfr] * 10 + 5, a = WScr + 64, b = a + 1024;                  // a resampler's input has 48 free ints before it
            if (old != 0)
                for (int k = 0; k < ms * old; k++) w[a + k] = st[c + CXBuf + k];
            for (int pass = old == 0 ? 1 : 0; pass < 2; pass++)
            {
                int rs = pass == 0 ? EResampler : c + CResampler;
                InitResampler(st, rs, tab, pass == 0 ? old * 1000 : api, pass == 0 ? api : fs * 1000, pass);
                if (old != 0) Resample(st, rs, tab, w, pass == 0 ? a : b, pass == 0 ? b : a, ms * (pass == 0 ? old : api / 1000), b + 2560);
            }
            if (old != 0)
                for (int k = 0; k < ms * fs; k++) st[c + CXBuf + k] = w[a + k];
        }
        st[c + CPrevApiRate] = api;
    }

    // silk_setup_fs
    private static void SetupRate(ArrayView<int> st, int c, int fs, int payload)
    {
        int subframes = payload == 10 ? 2 : 4;
        if (st[c + CFs] != fs)
        {
            ResetPrediction(st, c);
            st[c + CFs] = fs;
        }
        st[c + CPacketMs] = payload;
        st[c + CFramesPerPacket] = payload == 10 ? 1 : payload / 20;
        st[c + CNbSubfr] = subframes;
        st[c + CSubfr] = 5 * fs;
        st[c + CFrame] = 5 * fs * subframes;
        st[c + CPitchWin] = (subframes * 5 + 4) * fs;                                         // FIND_PITCH_LPC_WIN_MS, _2_SF
        st[c + CLpcOrder] = fs == 16 ? 16 : 10;
        st[c + CLtpMem] = 20 * fs;
        st[c + CLaPitch] = 2 * fs;
        st[c + CMaxLag] = 18 * fs;
    }

    // What both a new rate and the side channel's return start over with.
    private static void ResetPrediction(ArrayView<int> st, int c)
    {
        for (int k = 0; k < NInts; k++) st[c + CNsq + k] = 0;
        for (int k = 0; k < MaxLpc; k++) st[c + CPrevNlsf + k] = 0;
        st[c + CLastGain] = 10;
        st[c + CHarmSmooth] = 0;
        st[c + CTiltSmooth] = 0;
        st[c + CLpState] = 0;
        st[c + CLpState + 1] = 0;
        st[c + CPrevLag] = 100;
        st[c + CNsq + NLagPrev] = 100;
        st[c + CNsq + NPrevGain] = 65536;
        st[c + CPrevSignal] = NoActivity;
        st[c + CFirstFrame] = 1;
    }

    // silk_setup_complexity
    private static void SetupComplexity(ArrayView<int> st, int c, int complexity)
    {
        int fs = st[c + CFs];
        int level = complexity < 4 ? complexity : complexity < 6 ? 4 : complexity < 8 ? 5 : 6;
        int pitch, threshold, pitchOrder, shapeOrder, states, survivors;
        if (level == 0 || level == 2) { pitch = 0; threshold = 52429; pitchOrder = 6; shapeOrder = 12; states = level == 0 ? 1 : 2; survivors = 2; }
        else if (level == 1 || level == 3) { pitch = 1; threshold = 49807; pitchOrder = 8; shapeOrder = 14; states = level == 1 ? 1 : 2; survivors = level == 1 ? 3 : 4; }
        else if (level == 4) { pitch = 1; threshold = 48497; pitchOrder = 10; shapeOrder = 16; states = 2; survivors = 6; }
        else if (level == 5) { pitch = 1; threshold = 47186; pitchOrder = 12; shapeOrder = 20; states = 3; survivors = 8; }
        else { pitch = 2; threshold = 45875; pitchOrder = 16; shapeOrder = 24; states = 4; survivors = 16; }
        st[c + CPitchComplexity] = pitch;
        st[c + CPitchThreshold] = threshold;
        st[c + CPitchOrder] = IMIN(pitchOrder, st[c + CLpcOrder]);
        st[c + CShapeOrder] = shapeOrder;
        st[c + CLaShape] = (level == 0 || level == 2 ? 3 : 5) * fs;
        st[c + CShapeWin] = 5 * fs + 2 * st[c + CLaShape];
        st[c + CStates] = states;
        st[c + CInterpolate] = level >= 4 ? 1 : 0;
        st[c + CSurvivors] = survivors;
        st[c + CWarping] = level >= 4 ? fs * 983 : 0;                                         // SILK_FIX_CONST(WARPING_MULTIPLIER, 16)
    }

    // ---- the packet's end ----

    /// <summary>What silk_Encode does after its last frame: the flags at the packet's start, whether there is anything to send, the bits' account, and <see cref="Info"/>.</summary>
    public static void EndKernel(Index1D i, ArrayView<int> ctl, ArrayView<int> st, ArrayView<int> w, ArrayView<byte> output)
    {
        int c0 = Channel(0), channels = ctl[(int)Ctl.ChannelsInternal], prefill = ctl[(int)Ctl.Prefill], payload = ctl[(int)Ctl.PayloadMs];
        int bytes = w[WVars + VBytes], frames = st[c0 + CFramesPerPacket];
        st[EAllowSwitch] = 0;
        if (prefill == 0)
        {
            var enc = LoadEnc(w, WEnc);
            uint flags = 0;
            bool dtx = true;
            for (int n = 0; n < channels; n++)
            {
                int c = Channel(n);
                for (int k = 0; k < frames; k++) flags = flags << 1 | (uint)st[c + CVadFlags + k];
                flags = flags << 1 | (uint)st[c + CLbrrFlag];
                if (st[c + CInDtx] == 0) dtx = false;
            }
            OpusRangeEncoderGpu.PatchInitialBits(ref enc, output, ctl[(int)Ctl.OutAt], flags, (frames + 1) * channels);
            SaveEnc(w, WEnc, ref enc);
            if (dtx) bytes = 0;
            int exceeded = st[EBitsExceeded] + bytes * 8 - ctl[(int)Ctl.BitRate] * payload / 1000;
            st[EBitsExceeded] = LIMIT(exceeded, 0, 10000);
            // SPEECH_ACTIVITY_DTX_THRES, and up from there to 1 within MAX_BANDWIDTH_SWITCH_DELAY_MS
            int threshold = SMLAWB(13, 3188, st[ETimeSinceSwitch]);
            if (st[c0 + CSpeechActivity] < threshold)
            {
                st[EAllowSwitch] = 1;
                st[ETimeSinceSwitch] = 0;
            }
            else st[ETimeSinceSwitch] += payload;
        }
        st[EPrevChannelsInternal] = channels;
        if (prefill != 0)
            for (int n = 0; n < channels; n++) st[Channel(n) + CPrefill] = 0;
        int signal = st[c0 + CIndices + IxSignal], offset = st[c0 + CIndices + IxOffset];
        w[(int)Info.Bytes] = bytes;
        w[(int)Info.InternalRate] = st[c0 + CFs] * 1000;
        w[(int)Info.AllowBandwidthSwitch] = st[EAllowSwitch];
        w[(int)Info.WidebandWithoutFilter] = st[c0 + CFs] == 16 && st[c0 + CLpMode] == 0 ? 1 : 0;
        w[(int)Info.SwitchReady] = w[WVars + VSwitchReady];
        w[(int)Info.StereoWidthQ14] = ctl[(int)Ctl.ToMono] != 0 ? 0 : st[ESmoothWidth];
        w[(int)Info.HpSmoothQ15] = st[c0 + CHpSmooth];
        w[(int)Info.SignalType] = signal;
        w[(int)Info.OffsetQ10] = QuantizationOffset(signal, offset);
        w[(int)Info.Rng] = w[WEnc + 5];
        w[(int)Info.BitsTotal] = w[WEnc + 4];
    }

    // silk_Quantization_Offsets_Q10
    private static int QuantizationOffset(int signal, int offset) => signal >> 1 != 0 ? (offset == 0 ? 32 : 100) : offset == 0 ? 100 : 240;

    // ---- the resampler ----

    // silk_resampler_init
    private static void InitResampler(ArrayView<int> st, int rs, ArrayView<int> tab, int hzIn, int hzOut, int forEncoder)
    {
        for (int k = 0; k < RsInts; k++) st[rs + k] = 0;
        int idIn = RateId(hzIn), idOut = RateId(hzOut), up2x = 0, function = SilkResamplerConstants.USE_COPY, order = 0, fracs = 0, coefs = 0;
        st[rs + RsDelay] = forEncoder != 0 ? tab[T.DelayEnc + 3 * idIn + idOut] : tab[T.DelayDec + 5 * idIn + idOut];
        st[rs + RsFsIn] = hzIn / 1000;
        st[rs + RsFsOut] = hzOut / 1000;
        st[rs + RsBatch] = hzIn / 100;
        if (hzOut > hzIn)
        {
            if (hzOut == 2 * hzIn) function = SilkResamplerConstants.USE_UP2_HQ_WRAPPER;
            else
            {
                function = SilkResamplerConstants.USE_IIR_FIR;
                order = 8;
                up2x = 1;
            }
        }
        else if (hzOut < hzIn)
        {
            function = SilkResamplerConstants.USE_DOWN_FIR;
            fracs = 1;
            order = 36;
            if (hzOut * 4 == hzIn * 3) { fracs = 3; order = 18; coefs = T.Coefs3To4; }
            else if (hzOut * 3 == hzIn * 2) { fracs = 2; order = 18; coefs = T.Coefs2To3; }
            else if (hzOut * 2 == hzIn) { order = 24; coefs = T.Coefs1To2; }
            else if (hzOut * 3 == hzIn) coefs = T.Coefs1To3;
            else if (hzOut * 4 == hzIn) coefs = T.Coefs1To4;
            else coefs = T.Coefs1To6;
        }
        int ratio = (hzIn << (14 + up2x)) / hzOut << 2;
        while (SMULWW(ratio, hzOut) < hzIn << up2x) ratio++;
        st[rs + RsFunction] = function;
        st[rs + RsInvRatio] = ratio;
        st[rs + RsOrder] = order;
        st[rs + RsFracs] = fracs;
        st[rs + RsCoefs] = coefs;
    }

    // 8, 12, 16, 24 and 48 kHz
    private static int RateId(int hz) => hz == 8000 ? 0 : hz == 12000 ? 1 : hz == 16000 ? 2 : hz == 24000 ? 3 : 4;

    /// <summary>
    /// silk_resampler: <paramref name="len"/> samples at w[<paramref name="inAt"/>] (with 48 free ints before them) to w[<paramref name="outAt"/>]. The reference puts the
    /// samples kept from the last call before the first of this one and runs one millisecond, then 10 ms at a time; each of these runs starts the output's clock anew.
    /// </summary>
    private static void Resample(ArrayView<int> st, int rs, ArrayView<int> tab, ArrayView<int> w, int inAt, int outAt, int len, int scr)
    {
        int function = st[rs + RsFunction], delay = st[rs + RsDelay], order = st[rs + RsOrder], ratio = st[rs + RsInvRatio];
        int x = inAt - delay;
        for (int k = 0; k < delay; k++) w[x + k] = st[rs + RsDelayBuf + k];
        for (int k = 0; k < delay; k++) st[rs + RsDelayBuf + k] = w[inAt + len - delay + k];
        if (function == SilkResamplerConstants.USE_COPY)
        {
            for (int k = 0; k < len; k++) w[outAt + k] = w[x + k];
            return;
        }
        bool down = function == SilkResamplerConstants.USE_DOWN_FIR, up2 = function == SilkResamplerConstants.USE_UP2_HQ_WRAPPER;
        for (int k = 0; k < order; k++) w[scr + k] = st[rs + RsFir + k];
        int left = len, n = st[rs + RsFsIn];
        while (left > 0)
        {
            n = IMIN(n, left);
            if (down) FilterAr2(st, rs, tab, st[rs + RsCoefs], w, x, scr + order, n);
            else Up2Hq(st, rs, w, x, up2 ? outAt : scr + order, n);
            if (up2) outAt += 2 * n;
            else
            {
                int end = n << (down ? 16 : 17);
                for (int index = 0; index < end; index += ratio)
                    w[outAt++] = down ? InterpolateDown(w, scr + (index >> 16), tab, st[rs + RsCoefs] + 2, order, st[rs + RsFracs], index & 0xFFFF)
                        : InterpolateUp(w, scr + (index >> 16), tab, index & 0xFFFF);
                int from = scr + (down ? n : 2 * n);
                for (int k = 0; k < order; k++) w[scr + k] = w[from + k];
            }
            x += n;
            left -= n;
            n = st[rs + RsBatch];
        }
        for (int k = 0; k < order; k++) st[rs + RsFir + k] = w[scr + k];
    }

    // silk_resampler_private_AR2
    private static void FilterAr2(ArrayView<int> st, int rs, ArrayView<int> tab, int coefs, ArrayView<int> w, int x, int y, int n)
    {
        int s0 = st[rs + RsIir], s1 = st[rs + RsIir + 1], a0 = tab[coefs], a1 = tab[coefs + 1];
        for (int k = 0; k < n; k++)
        {
            int v = s0 + (w[x + k] << 8);
            w[y + k] = v;
            v <<= 2;
            s0 = SMLAWB(s1, v, a0);
            s1 = SMULWB(v, a1);
        }
        st[rs + RsIir] = s0;
        st[rs + RsIir + 1] = s1;
    }

    // silk_resampler_private_up2_HQ: three all-pass sections for the even samples, three for the odd ones
    private static void Up2Hq(ArrayView<int> st, int rs, ArrayView<int> w, int x, int y, int n)
    {
        for (int odd = 0; odd < 2; odd++)
        {
            int s = rs + RsIir + 3 * odd, s0 = st[s], s1 = st[s + 1], s2 = st[s + 2];
            int c0 = odd == 0 ? 1746 : 6854, c1 = odd == 0 ? 14986 : 25769, c2 = odd == 0 ? 39083 - 65536 : 55542 - 65536;
            for (int k = 0; k < n; k++)
            {
                int v = w[x + k] << 10;
                int d = SMULWB(v - s0, c0), a = s0 + d;
                s0 = v + d;
                d = SMULWB(a - s1, c1);
                int b = s1 + d;
                s1 = a + d;
                d = SMLAWB(b - s2, b - s2, c2);
                a = s2 + d;
                s2 = b + d;
                w[y + 2 * k + odd] = SAT16(RSHIFT_ROUND(a, 10));
            }
            st[s] = s0;
            st[s + 1] = s1;
            st[s + 2] = s2;
        }
    }

    // silk_resampler_private_IIR_FIR_INTERPOL, one sample
    private static int InterpolateUp(ArrayView<int> w, int at, ArrayView<int> tab, int frac)
    {
        int index = SMULWB(frac, 12), a = T.FracFir12 + 4 * index, b = T.FracFir12 + 4 * (11 - index), sum = 0;
        for (int k = 0; k < 4; k++) sum += w[at + k] * tab[a + k] + w[at + 7 - k] * tab[b + k];
        return SAT16(RSHIFT_ROUND(sum, 15));
    }

    // silk_resampler_private_down_FIR_INTERPOL, one sample
    private static int InterpolateDown(ArrayView<int> w, int at, ArrayView<int> tab, int fir, int order, int fracs, int frac)
    {
        int half = order >> 1, sum = 0;
        if (fracs == 1)
        {
            for (int k = 0; k < half; k++) sum = SMLAWB(sum, w[at + k] + w[at + order - 1 - k], tab[fir + k]);
        }
        else
        {
            int index = SMULWB(frac, fracs), a = fir + half * index, b = fir + half * (fracs - 1 - index);
            for (int k = 0; k < half; k++) sum = SMLAWB(SMLAWB(sum, w[at + k], tab[a + k]), w[at + order - 1 - k], tab[b + k]);
        }
        return SAT16(RSHIFT_ROUND(sum, 6));
    }
}

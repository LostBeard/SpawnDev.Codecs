// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// All tables of the SILK encoder in one int view: a kernel then binds one view for them, and WebGPU has no 8 or 16 bit storage of its own anyway.

namespace SpawnDev.Codecs.Audio.Opus.Silk;

/// <summary>Where each table is in the encoder's table view (ints), and the view's contents.</summary>
internal static class SilkEncoderTab
{
    // inverse CDFs
    public const int Gain = 0, DeltaGain = Gain + 24, PitchLag = DeltaGain + 41, PitchDelta = PitchLag + 32, PitchContour = PitchDelta + 21,
        PitchContourNb = PitchContour + 34, PitchContour10Ms = PitchContourNb + 11, PitchContour10MsNb = PitchContour10Ms + 12,
        LtpPerIndex = PitchContour10MsNb + 3, LtpGain = LtpPerIndex + 3, LtpScale = LtpGain + 56, TypeOffsetVad = LtpScale + 3, TypeOffsetNoVad = TypeOffsetVad + 4,
        NlsfExt = TypeOffsetNoVad + 2, NlsfInterpolation = NlsfExt + 7, Uniform3 = NlsfInterpolation + 5, Uniform4 = Uniform3 + 3, Uniform5 = Uniform4 + 4,
        Uniform6 = Uniform5 + 5, Uniform8 = Uniform6 + 6, RateLevels = Uniform8 + 8, PulsesPerBlock = RateLevels + 18, Sign = PulsesPerBlock + 180,
        Lsb = Sign + 42, LbrrFlags = Lsb + 2, StereoJoint = LbrrFlags + 10, StereoMidOnly = StereoJoint + 25, ShellOffsets = StereoMidOnly + 2,
        Shell = ShellOffsets + 17, IcdfEnd = Shell + 4 * 152;
    // costs and codebooks
    public const int LtpGainBits = IcdfEnd, LtpVq = LtpGainBits + 56, LtpVqGain = LtpVq + 56 * 5, PulsesPerBlockBits = LtpVqGain + 56, RateLevelsBits = PulsesPerBlockBits + 162,
        MaxPulses = RateLevelsBits + 18, StereoPred = MaxPulses + 4, CosTab = StereoPred + 16, Nlsf = CosTab + 129;
    // rate control and filters
    public const int TargetRateNb = Nlsf + 2 * NlsfBookInts, TargetRateMb = TargetRateNb + 107, TargetRateWb = TargetRateMb + 155, TransitionB = TargetRateWb + 191,
        TransitionA = TransitionB + 15, SineFreq = TransitionA + 10;
    // pitch
    public const int LagsStage2 = SineFreq + 27, LagsStage210Ms = LagsStage2 + 44, LagsStage3 = LagsStage210Ms + 6, LagsStage310Ms = LagsStage3 + 136,
        LagRange3 = LagsStage310Ms + 24, LagRange310Ms = LagRange3 + 24;
    // resampler
    public const int DelayEnc = LagRange310Ms + 4, DelayDec = DelayEnc + 15, FracFir12 = DelayDec + 15, Coefs3To4 = FracFir12 + 48, Coefs2To3 = Coefs3To4 + 29,
        Coefs1To2 = Coefs2To3 + 20, Coefs1To3 = Coefs1To2 + 14, Coefs1To4 = Coefs1To3 + 20, Coefs1To6 = Coefs1To4 + 20, Coefs2To3Lq = Coefs1To6 + 20,
        Count = Coefs2To3Lq + 6;

    /// <summary>Ints of one NLSF codebook: narrow and medium band at <see cref="Nlsf"/>, wide band after it. Both have the wide one's size.</summary>
    public const int NlsfBookInts = 1536;
    /// <summary>A codebook's tables, from its start: silk_NLSF_CB_struct.</summary>
    public const int CbNlsfQ8 = 0, CbWeightQ9 = 512, CbIcdf = 1024, CbPredQ8 = 1088, CbEcSel = 1118, CbEcIcdf = 1374, CbEcRates = 1446, CbDeltaMin = 1518;

    /// <summary>The view's contents.</summary>
    public static int[] Build()
    {
        var t = new int[Count];
        void Put(int at, int next, int[] values)
        {
            if (values.Length > next - at) throw new InvalidOperationException($"SILK encoder table at {at}: {values.Length} values, {next - at} expected.");
            values.CopyTo(t, at);
        }
        void Bytes(int at, int next, byte[] v) => Put(at, next, v.Select(x => (int)x).ToArray());
        void SBytes(int at, int next, sbyte[] v) => Put(at, next, v.Select(x => (int)x).ToArray());
        void Shorts(int at, int next, short[] v) => Put(at, next, v.Select(x => (int)x).ToArray());

        Bytes(Gain, DeltaGain, SilkIcdfTables.Gain);
        Bytes(DeltaGain, PitchLag, SilkIcdfTables.DeltaGain);
        Bytes(PitchLag, PitchDelta, SilkIcdfTables.PitchLag);
        Bytes(PitchDelta, PitchContour, SilkIcdfTables.PitchDelta);
        Bytes(PitchContour, PitchContourNb, SilkIcdfTables.PitchContour);
        Bytes(PitchContourNb, PitchContour10Ms, SilkIcdfTables.PitchContourNb);
        Bytes(PitchContour10Ms, PitchContour10MsNb, SilkIcdfTables.PitchContour10Ms);
        Bytes(PitchContour10MsNb, LtpPerIndex, SilkIcdfTables.PitchContour10MsNb);
        Bytes(LtpPerIndex, LtpGain, SilkIcdfTables.LtpPerIndex);
        Bytes(LtpGain, LtpScale, [.. SilkIcdfTables.LtpGain0, .. SilkIcdfTables.LtpGain1, .. SilkIcdfTables.LtpGain2]);
        Bytes(LtpScale, TypeOffsetVad, SilkIcdfTables.LtpScale);
        Bytes(TypeOffsetVad, TypeOffsetNoVad, SilkIcdfTables.TypeOffsetVad);
        Bytes(TypeOffsetNoVad, NlsfExt, SilkIcdfTables.TypeOffsetNoVad);
        Bytes(NlsfExt, NlsfInterpolation, SilkIcdfTables.NlsfExt);
        Bytes(NlsfInterpolation, Uniform3, SilkIcdfTables.NlsfInterpolationFactor);
        Bytes(Uniform3, Uniform4, SilkIcdfTables.Uniform3);
        Bytes(Uniform4, Uniform5, SilkIcdfTables.Uniform4);
        Bytes(Uniform5, Uniform6, SilkIcdfTables.Uniform5);
        Bytes(Uniform6, Uniform8, SilkIcdfTables.Uniform6);
        Bytes(Uniform8, RateLevels, SilkIcdfTables.Uniform8);
        Bytes(RateLevels, PulsesPerBlock, SilkIcdfTables.RateLevels);
        Bytes(PulsesPerBlock, Sign, SilkIcdfTables.PulsesPerBlock);
        Bytes(Sign, Lsb, SilkIcdfTables.Sign);
        Bytes(Lsb, LbrrFlags, SilkIcdfTables.Lsb);
        Bytes(LbrrFlags, StereoJoint, SilkEncoderTables.LbrrFlags);
        Bytes(StereoJoint, StereoMidOnly, SilkStereoTables.StereoPredJointIcdf);
        Bytes(StereoMidOnly, ShellOffsets, SilkStereoTables.StereoOnlyCodeMidIcdf);
        Bytes(ShellOffsets, Shell, SilkShellCodeTables.Offsets);
        Bytes(Shell, Shell + 152, SilkShellCodeTables.Table0);
        Bytes(Shell + 152, Shell + 304, SilkShellCodeTables.Table1);
        Bytes(Shell + 304, Shell + 456, SilkShellCodeTables.Table2);
        Bytes(Shell + 456, IcdfEnd, SilkShellCodeTables.Table3);

        Bytes(LtpGainBits, LtpVq, SilkEncoderTables.LtpGainBitsQ5);
        SBytes(LtpVq, LtpVqGain, [.. SilkLtpGainTables.Vq0, .. SilkLtpGainTables.Vq1, .. SilkLtpGainTables.Vq2]);
        Bytes(LtpVqGain, PulsesPerBlockBits, SilkEncoderTables.LtpVqGainQ7);
        Bytes(PulsesPerBlockBits, RateLevelsBits, SilkEncoderTables.PulsesPerBlockBitsQ5);
        Bytes(RateLevelsBits, MaxPulses, SilkEncoderTables.RateLevelsBitsQ5);
        Bytes(MaxPulses, StereoPred, SilkEncoderTables.MaxPulses);
        Shorts(StereoPred, CosTab, SilkStereoTables.StereoPredQuantQ13);
        Shorts(CosTab, Nlsf, SilkLsfCosTab.Q12);
        for (int k = 0; k < 2; k++)
        {
            var b = k == 0 ? SilkNlsfCodebookTables.NbMb : SilkNlsfCodebookTables.Wb;
            int at = Nlsf + k * NlsfBookInts;
            Bytes(at + CbNlsfQ8, at + CbWeightQ9, b.Cb1NlsfQ8);
            Shorts(at + CbWeightQ9, at + CbIcdf, b.Cb1WghtQ9);
            Bytes(at + CbIcdf, at + CbPredQ8, b.Cb1Icdf);
            Bytes(at + CbPredQ8, at + CbEcSel, b.PredQ8);
            Bytes(at + CbEcSel, at + CbEcIcdf, b.EcSel);
            Bytes(at + CbEcIcdf, at + CbEcRates, b.EcIcdf);
            Bytes(at + CbEcRates, at + CbDeltaMin, b.EcRatesQ5);
            Shorts(at + CbDeltaMin, at + NlsfBookInts, b.DeltaMinQ15);
        }

        Bytes(TargetRateNb, TargetRateMb, SilkEncoderTables.TargetRateNb21);
        Bytes(TargetRateMb, TargetRateWb, SilkEncoderTables.TargetRateMb21);
        Bytes(TargetRateWb, TransitionB, SilkEncoderTables.TargetRateWb21);
        Put(TransitionB, TransitionA, SilkEncoderTables.TransitionLpBQ28);
        Put(TransitionA, SineFreq, SilkEncoderTables.TransitionLpAQ28);
        Shorts(SineFreq, LagsStage2, SilkEncoderTables.SineWindowFreqQ16);
        SBytes(LagsStage2, LagsStage210Ms, SilkPitchContourTables.Stage2);
        SBytes(LagsStage210Ms, LagsStage3, SilkPitchContourTables.Stage210Ms);
        SBytes(LagsStage3, LagsStage310Ms, SilkPitchContourTables.Stage3);
        SBytes(LagsStage310Ms, LagRange3, SilkPitchContourTables.Stage310Ms);
        SBytes(LagRange3, LagRange310Ms, SilkEncoderTables.LagRangeStage3);
        SBytes(LagRange310Ms, DelayEnc, SilkEncoderTables.LagRangeStage310Ms);

        // delay_matrix_enc (rows: 8, 12, 16, 24, 48 kHz in; columns: 8, 12, 16 out) and delay_matrix_dec (rows: 8, 12, 16 in; columns: 8, 12, 16, 24, 48 out)
        Put(DelayEnc, DelayDec, [6, 0, 3, 0, 7, 3, 0, 1, 10, 0, 2, 6, 18, 10, 12]);
        Put(DelayDec, FracFir12, [4, 0, 2, 0, 0, 0, 9, 4, 7, 4, 0, 3, 12, 7, 7]);
        Shorts(FracFir12, Coefs3To4, SilkResamplerTables.FracFir12);
        Shorts(Coefs3To4, Coefs2To3, SilkResamplerTables.Coefs3To4);
        Shorts(Coefs2To3, Coefs1To2, SilkResamplerTables.Coefs2To3);
        Shorts(Coefs1To2, Coefs1To3, SilkResamplerTables.Coefs1To2);
        Shorts(Coefs1To3, Coefs1To4, SilkResamplerTables.Coefs1To3);
        Shorts(Coefs1To4, Coefs1To6, SilkResamplerTables.Coefs1To4);
        Shorts(Coefs1To6, Coefs2To3Lq, SilkResamplerTables.Coefs1To6);
        Shorts(Coefs2To3Lq, Count, SilkEncoderTables.Resampler23LqCoefs);
        return t;
    }
}

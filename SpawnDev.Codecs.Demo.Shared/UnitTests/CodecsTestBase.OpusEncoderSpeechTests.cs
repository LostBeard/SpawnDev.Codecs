// OpusEncoderGpu's SILK and hybrid modes against LIBOPUS 1.5.2 (fixed point): every packet byte for byte, and the final range after it (TestData/OpusEncSpeech,
// scripts/audio/make_opus_speech_encoder_fixtures.py). The input is a real voice, or music; what a case needs of it - another rate, stereo, something above 8 kHz, pauses - both sides
// make from it with integers. A case ends at its first difference, and a test tells the first difference of each of its cases: together they say what is wrong.

using System.Text;
using System.Text.RegularExpressions;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Opus.Silk;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Audio.Opus.Silk.SilkEncoderGpu;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string OpusSpeechPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.OpusEncSpeech.";

    private const string SpeechComplexities = @"^silk_c\d$", SpeechRates = @"_from\d+$", SpeechDurations = @"^silk_(\d+ms|durations)$", SpeechBitrates = @"^silk_(cbr_|vbr_|cvbr_|tight|max$)",
        SpeechStereo = "^silk_stereo", SpeechFec = "^silk_fec", SpeechDtx = "^silk_dtx", SpeechOptions = "^silk_(voip|nopred|reset|maxbw)", SpeechBandwidths = "^silk_bandwidths",
        HybridLayouts = "^hybrid_(swb|fb)_", HybridComplexities = @"^hybrid_c\d$", HybridOptions = @"^hybrid_(?!swb_|fb_|c\d$)", SpeechModes = "^modes_", SpeechAuto = "^auto_",
        AnalysedSpeech = "^analysis_(voice|hybrid|fec|8k)", AnalysedMusic = "^analysis_(music|onoff)", AnalysedTurns = "^analysis_(turns|signal|reset|durations)",
        AnalysedCelt = "^analysis_celt", AnalysedDtx = "^analysis_dtx", AnalysedAhead = "^analysis_ahead";

    private static readonly string[] SpeechGroups =
    {
        SpeechComplexities, SpeechRates, SpeechDurations, SpeechBitrates, SpeechStereo, SpeechFec, SpeechDtx, SpeechOptions, SpeechBandwidths, HybridLayouts, HybridComplexities, HybridOptions,
        SpeechModes, SpeechAuto, AnalysedSpeech, AnalysedMusic, AnalysedTurns, AnalysedCelt, AnalysedDtx, AnalysedAhead,
    };

    private sealed record OpusSpeechCase(string Name, int Rate, int Channels, string Application, string Sound, int Packets, string Settings, string Changes);

    // sound() of the script: count samples of each channel from the first on, interleaved
    private static short[] OpusSpeechSound((short[] Voice, short[] Music) sources, string kind, int rate, int channels, long first, int count)
    {
        static long Floor(long a, long b) => a >= 0 ? a / b : -((-a + b - 1) / b);
        long At(long i)
        {
            bool music = kind == "music" || (kind == "turns" && i / rate % 6 >= 3);
            var source = music ? sources.Music : sources.Voice;
            long p = i * (music ? 48000 : 16000), k = p / rate, f = p % rate;
            return Floor(source[(int)(k % source.Length)] * (rate - f) + source[(int)((k + 1) % source.Length)] * f, rate);
        }
        var sound = new short[count * channels];
        for (int s = 0; s < count; s++)
        {
            long i = first + s, beat = i % (4L * rate);
            uint seed = unchecked((uint)(i * 1103515245 + 12345));
            seed = unchecked((seed ^ (seed >> 15)) * 2246822519u);
            long noise = (long)(seed >> 16) - 32768;
            bool silent = kind is "pauses" or "hiss" && beat >= rate && beat < rate * 11L / 5;
            for (int c = 0; c < channels; c++)
            {
                long v = channels == 1 ? At(i) : c == 0 ? (At(i) * 3 + At(i + rate)) >> 2 : (At(i + rate / 2000) * 2 + At(i + 2 * rate) * 2) >> 2;
                if (rate > 16000 && kind != "music") v += (v * noise) >> 18;
                if (silent) v = kind == "pauses" ? 0 : (noise >> 13) >> 1;
                sound[s * channels + c] = (short)Math.Clamp(v, short.MinValue, short.MaxValue);
            }
        }
        return sound;
    }

    private static readonly Dictionary<string, int> OpusSpeechWords = new()
    {
        ["auto"] = -1000, ["max"] = -1, ["nb"] = 0, ["mb"] = 1, ["wb"] = 2, ["swb"] = 3, ["fb"] = 4, ["voice"] = 3001, ["music"] = 3002, ["silk"] = 1000, ["celt"] = 1002,
    };

    private static void OpusSpeechSettings(Dictionary<string, int> settings, string text)
    {
        foreach (var part in text.Split(',', StringSplitOptions.RemoveEmptyEntries))
        {
            var kv = part.Split('=');
            settings[kv[0]] = OpusSpeechWords.TryGetValue(kv[1], out int word) ? word : int.Parse(kv[1]);
        }
    }

    // Null: all packets are libopus's. Otherwise the first difference.
    private static async Task<string?> RunOpusSpeechCaseAsync(Accelerator acc, OpusSpeechCase c, (short[] Voice, short[] Music) sources, Func<int, OpusEncoderGpu, string?>? stages = null)
    {
        var expected = new List<(byte[] Data, uint Range)>();
        byte[] file = ReadEmbedded(OpusSpeechPrefix + c.Name + ".pkt");
        for (int i = 0; i < file.Length;)
        {
            int length = BitConverter.ToUInt16(file, i);
            expected.Add((file.AsSpan(i + 6, length).ToArray(), BitConverter.ToUInt32(file, i + 2)));
            i += 6 + length;
        }
        Equal(c.Packets, expected.Count, $"{c.Name} packets in the fixture");
        var now = new Dictionary<string, int>();
        OpusSpeechSettings(now, "us=20000,max=1500,bitrate=auto,vbr=1,cvbr=1,cx=9,bw=auto,maxbw=fb,fec=0,loss=0,dtx=0,fc=auto,signal=auto,dur=5000,pred=0,mode=auto,reset=0");
        OpusSpeechSettings(now, c.Settings);
        var changes = c.Changes.Split('|', StringSplitOptions.RemoveEmptyEntries).Select(t => t.Split(':')).ToDictionary(t => int.Parse(t[0]), t => t[1]);
        var app = c.Application == "voip" ? OpusEncoderApplication.Voip : c.Application == "lowdelay" ? OpusEncoderApplication.RestrictedLowDelay : OpusEncoderApplication.Audio;
        using var enc = new OpusEncoderGpu(acc, c.Rate, c.Channels, app);
        long at = 0;
        for (int p = 0; p < c.Packets; p++)
        {
            if (changes.TryGetValue(p, out var change)) OpusSpeechSettings(now, change);
            if (now["reset"] != 0) enc.Reset();
            now["reset"] = 0;
            if (stages?.Invoke(p, enc) is { } found) return found;
            enc.Bitrate = now["bitrate"];
            enc.Vbr = now["vbr"] != 0;
            enc.VbrConstraint = now["cvbr"] != 0;
            enc.Complexity = now["cx"];
            enc.Bandwidth = now["bw"] < 0 ? null : (OpusBandwidth)now["bw"];
            enc.MaxBandwidth = (OpusBandwidth)now["maxbw"];
            enc.InbandFec = (OpusInbandFec)now["fec"];
            enc.PacketLossPercent = now["loss"];
            enc.Dtx = now["dtx"] != 0;
            enc.ForceChannels = now["fc"] < 0 ? null : now["fc"];
            enc.Signal = (OpusEncoderSignal)now["signal"];
            enc.PredictionDisabled = now["pred"] != 0;
            enc.PacketDurationMs = now["dur"] == 5000 ? null : new[] { 2.5, 5, 10, 20, 40, 60, 80, 100, 120 }[now["dur"] - 5001];
            enc.Mode = now["mode"] switch { 1000 => OpusEncoderMode.Silk, 1002 => OpusEncoderMode.Celt, _ => OpusEncoderMode.Auto };
            int frame = (int)((long)c.Rate * now["us"] / 1_000_000);
            var pcm = OpusSpeechSound(sources, c.Sound, c.Rate, c.Channels, at, frame);
            at += enc.PacketSamples(frame);
            var got = await enc.EncodeAsync(pcm, frame, now["max"]);
            if (stages?.Invoke(p, enc) is { } stage) return stage;
            var want = expected[p];
            int same = 0;
            while (same < got.Length && same < want.Data.Length && got[same] == want.Data[same]) same++;
            string Hex(byte[] d) => Convert.ToHexString(d.AsSpan(0, Math.Min(d.Length, 20)));
            if (same < want.Data.Length || got.Length != want.Data.Length)
                return $"packet {p} of {c.Packets}, byte {same}: {got.Length} B {Hex(got)} is {want.Data.Length} B {Hex(want.Data)} in libopus";
            uint range = await enc.GetFinalRangeAsync();
            if (range != want.Range) return $"packet {p} of {c.Packets}: the same {got.Length} bytes, but the final range is {range:X8}, not {want.Range:X8}";
        }
        return null;
    }

    private static List<OpusSpeechCase> OpusSpeechCases()
        => Encoding.UTF8.GetString(ReadEmbedded(OpusSpeechPrefix + "cases.tsv")).Split('\n').Where(l => l.Length > 0).Skip(2).Select(l => l.TrimEnd('\r').Split('\t'))
            .Select(f => new OpusSpeechCase(f[0], int.Parse(f[1]), int.Parse(f[2]), f[3], f[4], int.Parse(f[5]), f[6], f[7])).ToList();

    private static (short[] Voice, short[] Music) OpusSpeechSources()
    {
        static short[] Read(string name)
        {
            byte[] raw = ReadEmbedded(OpusSpeechPrefix + name);
            var sound = new short[raw.Length / 2];
            Buffer.BlockCopy(raw, 0, sound, 0, raw.Length);
            return sound;
        }
        return (Read("voice16.s16"), Read("music48.s16"));
    }

    private async Task RunOpusSpeechAsync(string group)
    {
        var cases = OpusSpeechCases();
        foreach (var c in cases) Equal(1, SpeechGroups.Count(g => Regex.IsMatch(c.Name, g)), $"tests that have {c.Name}");
        cases.RemoveAll(c => !Regex.IsMatch(c.Name, group));
        True(cases.Count > 0, "there are cases");
        var sources = OpusSpeechSources();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var wrong = new List<string>();
            foreach (var c in cases)
                if (await RunOpusSpeechCaseAsync(acc, c, sources) is { } difference) wrong.Add($"{c.Name}: {difference}");
            foreach (var line in wrong) Console.WriteLine("[report] " + line);
            if (wrong.Count > 0) throw new Exception($"{wrong.Count} of {cases.Count} cases differ from libopus. {string.Join("; ", wrong)}");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    // Where a value of the tap is: in the encoder's state (of a channel, or its own) or in the work view
    private static (bool Work, int At) SilkField(string stage, string field, int ch)
    {
        int c = Channel(ch), ix = c + CIndices, q = c + CNsq;
        return field switch
        {
            "Fs" => (false, c + CFs), "Input" => (false, c + CInput), "LpState" => (false, c + CLpState), "LpFrame" => (false, c + CLpFrame), "LpMode" => (false, c + CLpMode),
            "VadNl" => (false, c + CVad + VaNl), "Speech" => (false, c + CSpeechActivity), "Quality" => (false, c + CQuality), "Tilt" => (false, c + CTilt), "Signal" => (false, ix + IxSignal),
            "NoSpeech" => (false, c + CNoSpeech), "InDtx" => (false, c + CInDtx), "LbrrEnabled" => (false, c + CLbrrEnabled), "Rate" => (true, WVars + VRates + ch),
            "HpSmooth" => (false, c + CHpSmooth), "BitsUsedLbrr" => (false, EBitsUsedLbrr), "BitsExceeded" => (false, EBitsExceeded), "TargetRate" => (true, WVars + VTargetRate),
            "Width" => (false, ESmoothWidth), "MidSideAmp" => (false, EMidSideAmp), "BitsTotal" => (true, WEnc + 4), "Rng" => (true, WEnc + 5),
            "Snr" => (false, c + CSnr), "XBuf" => (false, c + CXBuf), "Residual" => (true, WResPitch), "PredGain" => (true, WCtrl + KPredGain), "LtpCorr" => (false, c + CLtpCorr),
            "Lags" => (true, WCtrl + KPitch), "LagIndex" => (false, ix + IxLag), "Contour" => (false, ix + IxContour),
            "InputQuality" => (true, WCtrl + KInputQuality), "CodingQuality" => (true, WCtrl + KCodingQuality), "Offset" => (false, ix + IxOffset),
            "Ar0" or "Ar1" or "Ar2" or "Ar3" => (true, WCtrl + KAr + (field[2] - '0') * MaxShapeOrder), "Gains" => (true, WCtrl + KGains), "Lf" => (true, WCtrl + KLf),
            "Tilts" => (true, WCtrl + KTilt), "Harm" => (true, WCtrl + KHarm),
            "Ltp" => (true, WCtrl + KLtp), "LtpIndex" => (false, ix + IxLtp), "Per" => (false, ix + IxPer), "LtpScale" => (true, WCtrl + KLtpScale), "LtpGain" => (true, WCtrl + KLtpGain),
            "SumLogGain" => (false, c + CSumLogGain), "Interp" => (false, ix + IxInterp),
            "Nlsf" => (false, ix + IxNlsf), "PrevNlsf" => (false, c + CPrevNlsf), "Pred0" => (true, WCtrl + KPred), "Pred1" => (true, WCtrl + KPred + MaxLpc), "ResNrg" => (true, WCtrl + KResNrg),
            "ResNrgQ" => (true, WCtrl + KResNrgQ), "GainsUnq" => (true, WCtrl + KGainsUnq), "GainIndex" => (false, ix + IxGains), "LastGain" => (false, c + CLastGain),
            "LastGainPrev" => (true, WCtrl + KLastGainPrev), "Lambda" => (true, WCtrl + KLambda),
            "Seed" => (false, ix + IxSeed), "Pulses" => (false, c + CPulses), "Xq" => (false, q + NXq), "Shp" => (false, q + NShp), "Lpc" => (false, q + NLpc), "Ar" => (false, q + NAr),
            "LfAr" => (false, q + NLfAr), "Diff" => (false, q + NDiff), "LagPrev" => (false, q + NLagPrev), "PrevGain" => (false, q + NPrevGain),
            _ => throw new Exception($"the tap has a field {field} after {stage} that this test does not know"),
        };
    }

    /// <summary>
    /// A tool for when a packet differs: the values after each stage of the SILK encoder against a libopus that writes them down (CODECS_SILK_TAP: the folder of
    /// make_opus_speech_encoder_fixtures.py's .tap files; CODECS_SILK_CASES: a pattern for the cases). It tells the first value that differs in each case.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_SpeechStages_MatchLibopus()
    {
        string? folder = OperatingSystem.IsBrowser() ? null : Environment.GetEnvironmentVariable("CODECS_SILK_TAP");
        if (folder == null) throw new UnsupportedTestException("CODECS_SILK_TAP names no folder with libopus's values.");
        string only = Environment.GetEnvironmentVariable("CODECS_SILK_CASES") ?? "";
        var cases = OpusSpeechCases().Where(c => Regex.IsMatch(c.Name, only) && File.Exists(Path.Combine(folder, c.Name + ".tap"))).ToList();
        True(cases.Count > 0, "there are cases with a tap");
        var sources = OpusSpeechSources();
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            int wrong = 0;
            foreach (var c in cases)
            {
                // call block channel stage field values
                var tap = File.ReadLines(Path.Combine(folder, c.Name + ".tap")).Select(l => l.Split(' '))
                    .GroupBy(l => (int.Parse(l[0]), int.Parse(l[1]), l[3] == "Decide" ? -1 : int.Parse(l[2]), l[3])).ToDictionary(g => g.Key, g => g.ToList());
                int call = -1, packet = 0;
                string? difference = null;
                long values = 0;
                void Compare(SilkEncoderStages silk, string stage, int block, int channel)
                {
                    if (stage == "Decide" && block == 0) call++;
                    if (difference != null || !tap.TryGetValue((call, block, channel, stage), out var lines)) return;
                    var state = new int[silk.State.Length];
                    var work = new int[silk.Work.Length];
                    silk.State.CopyToCPU(state);
                    silk.Work.CopyToCPU(work);
                    foreach (var line in lines)
                    {
                        int ch = int.Parse(line[2]);
                        for (int k = 0; k < line.Length - 5; k++)
                        {
                            int want = int.Parse(line[5 + k]), got;
                            if (line[4] == "PredIx") got = state[EPredIx + block * 6 + k];
                            else if (line[4] == "MidOnly") got = state[EMidOnly + block];
                            else
                            {
                                var (inWork, at) = SilkField(stage, line[4], ch);
                                got = (inWork ? work : state)[at + k];
                            }
                            values++;
                            if (got == want) continue;
                            difference = $"packet {packet}, call {call}, frame {block}, channel {ch}: after {stage} {line[4]}[{k}] of {line.Length - 5} is {got}, not {want}";
                            return;
                        }
                    }
                }
                string? packets = await RunOpusSpeechCaseAsync(acc, c, sources, (p, enc) =>
                {
                    packet = p;
                    enc.SilkStageDone = Compare;
                    return difference;
                });
                if (packets != null) wrong++;
                Console.WriteLine($"[report] {c.Name}: {packets ?? "all packets agree"} ({values} values agree)");
            }
            Equal(0, wrong, $"cases of {cases.Count} that differ");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkComplexities() => await RunOpusSpeechAsync(SpeechComplexities);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkBandwidthsAndRates() => await RunOpusSpeechAsync(SpeechRates);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkDurations() => await RunOpusSpeechAsync(SpeechDurations);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkBitrates() => await RunOpusSpeechAsync(SpeechBitrates);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkStereo() => await RunOpusSpeechAsync(SpeechStereo);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkFec() => await RunOpusSpeechAsync(SpeechFec);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkDtx() => await RunOpusSpeechAsync(SpeechDtx);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkOptions() => await RunOpusSpeechAsync(SpeechOptions);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_SilkBandwidthChanges() => await RunOpusSpeechAsync(SpeechBandwidths);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_HybridLayouts() => await RunOpusSpeechAsync(HybridLayouts);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_HybridComplexities() => await RunOpusSpeechAsync(HybridComplexities);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_HybridOptions() => await RunOpusSpeechAsync(HybridOptions);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_ModeChanges() => await RunOpusSpeechAsync(SpeechModes);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Speech_AutomaticMode() => await RunOpusSpeechAsync(SpeechAuto);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_Voice() => await RunOpusSpeechAsync(AnalysedSpeech);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_Music() => await RunOpusSpeechAsync(AnalysedMusic);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_Turns() => await RunOpusSpeechAsync(AnalysedTurns);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_Celt() => await RunOpusSpeechAsync(AnalysedCelt);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_Dtx() => await RunOpusSpeechAsync(AnalysedDtx);

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusEncoderGpu_Analysis_HearsAhead() => await RunOpusSpeechAsync(AnalysedAhead);

    /// <summary>A file at complexity 10: its packets are the encoder's when that hears 1.9 s ahead, up to the end, where silence follows.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OggOpusEncoder_Complexity10_HearsAhead()
    {
        const int rate = 48000, samples = 5 * rate + 1234, frame = 960, ahead = 95 * frame;
        var pcm = OpusSpeechSound(OpusSpeechSources(), "turns", rate, 1, 0, samples);
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var options = new OggOpusEncodeOptions { Complexity = 10, Bitrate = 28000, Mode = OpusEncoderMode.Auto };
            using var input = acc.Allocate1D(pcm);
            var file = await OggOpusEncoder.EncodePacketsAsync(acc, input.View, rate, 1, options);
            using var enc = new OpusEncoderGpu(acc, rate, 1, OpusEncoderApplication.Audio) { Complexity = 10, Bitrate = 28000, Mode = OpusEncoderMode.Auto, VbrConstraint = options.VbrConstraint, PacketDurationMs = 20 };
            int packets = (samples + enc.Lookahead + frame - 1) / frame;
            Equal(packets, file.Packets.Count, "packets");
            var padded = new short[packets * frame];
            pcm.CopyTo(padded, 0);
            for (int k = 0; k < packets; k++)
            {
                int given = Math.Min(ahead, (packets - k) * frame);
                var packet = await enc.EncodeAsync(padded.AsMemory(k * frame, given), given, OpusEncoderGpu.MaxPacketBytes);
                True(packet.AsSpan().SequenceEqual(file.Packets[k].Data), $"packet {k} of {packets} is the encoder's");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

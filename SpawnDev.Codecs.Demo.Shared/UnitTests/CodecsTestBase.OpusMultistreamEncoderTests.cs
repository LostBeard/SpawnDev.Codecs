// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// OpusMultistreamEncoderGpu against libopus 1.5.2 (fixed point; all streams CELT, but for the cases auto_): the bytes of every packet, the final range after it and the OpusHead (TestData/OpusMultistreamEnc,
// scripts/audio/make_opus_multistream_encoder_fixtures.py).

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string OpusMultistreamEncPrefix = TestDataPrefix + "OpusMultistreamEnc.";

    /// <summary>Surround sound of 3 to 8 channels: every duration of a packet, constant and variable rate, input of 8 to 48 kHz, packets against their limit, too few bytes for the streams,
    /// no bitrate, a changing one, every option, a reset.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OpusMultistreamEncoderGpu_Surround_MatchesLibopus() => OpusMultistreamEncoderMatchesAsync(17, name => name.StartsWith("surround_"));

    /// <summary>Ambisonics with and without a matrix, separate channels, a layout with a shared and a silent channel, stereo streams coded in mono, and one stream alone.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OpusMultistreamEncoderGpu_OtherLayouts_MatchLibopus() => OpusMultistreamEncoderMatchesAsync(11, name => !name.StartsWith("surround_") && !name.StartsWith("analysis_") && !name.StartsWith("auto_"));

    /// <summary>Complexity 10: the tonality analysis of every stream; with a matrix it is the input's before it.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OpusMultistreamEncoderGpu_Analysis_MatchesLibopus() => OpusMultistreamEncoderMatchesAsync(5, name => name.StartsWith("analysis_"));

    /// <summary>Every stream takes the coder that libopus takes: SILK and hybrid streams beside CELT ones, with the mask of a surround sound, redundancy, silence, changes between the coders.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL")]
    public Task OpusMultistreamEncoderGpu_AutomaticMode_MatchesLibopus() => OpusMultistreamEncoderMatchesAsync(12, name => name.StartsWith("auto_"));

    private async Task OpusMultistreamEncoderMatchesAsync(int expected, Func<string, bool> take)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            short[] columns;
            using (var gz = new GZipStream(new MemoryStream(ReadEmbedded(OpusMultistreamEncPrefix + "input.pcm16.gz")), CompressionMode.Decompress))
            using (var ms = new MemoryStream())
            {
                gz.CopyTo(ms);
                columns = new short[ms.Length / 2];
                Buffer.BlockCopy(ms.ToArray(), 0, columns, 0, columns.Length * 2);
            }
            int total = columns.Length / 8, cases = 0, packets = 0, streams = 0;
            var failures = new List<string>();
            foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(OpusMultistreamEncPrefix + "cases.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                if (line[0] == '#') continue;
                string[] r = line.TrimEnd('\r').Split('\t');
                string name = r[0], layout = r[3];
                if (!take(name)) continue;
                cases++;
                int rate = int.Parse(r[1]), channels = int.Parse(r[2]), frame = int.Parse(r[5]), most = int.Parse(r[6]);
                var application = Enum.Parse<OpusEncoderApplication>(r[4]);
                var settings = r[7] == "-" ? Array.Empty<string[]>() : r[7].Split(' ').Select(s => s.Split(':', '=')).ToArray();
                uint[] ranges = r[8].Split(',').Select(x => Convert.ToUInt32(x, 16)).ToArray();
                byte[] head = Convert.FromHexString(r[9]), stream = ReadEmbedded(OpusMultistreamEncPrefix + name + ".opusp");
                using var enc = Create(acc, rate, channels, layout, application);
                // one mono stream: OpusEncoderGpu itself makes the same packets
                using var single = channels == 1 ? new OpusEncoderGpu(acc, rate, 1, application) : null;
                if (!name.StartsWith("auto_"))
                {
                    enc.Mode = OpusEncoderMode.Celt;
                    if (single != null) single.Mode = OpusEncoderMode.Celt;
                }
                using var dec = OpusLayout.Of(head)!.Decoder(acc);
                string? wrong = enc.GetOpusHead().AsSpan().SequenceEqual(head) ? null : $"OpusHead {Convert.ToHexString(enc.GetOpusHead())}";
                streams += enc.StreamCount;
                for (int p = 0, at = 0; p < ranges.Length && wrong == null; p++, packets++)
                {
                    foreach (var s in settings.Where(s => int.Parse(s[0]) == p)) Apply(enc, single, s);
                    var pcm = new short[frame * channels];
                    for (int i = 0; i < frame; i++)
                        for (int c = 0; c < channels; c++) pcm[i * channels + c] = columns[8 * ((p * frame + i + 1237 * (c / 8)) % total) + c % 8];
                    int length = stream[at] | stream[at + 1] << 8;
                    byte[] want = stream.AsSpan(at + 2, length).ToArray(), got = await enc.EncodePacketAsync(pcm, frame, most);
                    at += 2 + length;
                    wrong = Difference($"packet {p}", got, want);
                    if (wrong != null) break;
                    uint range = await enc.GetFinalRangeAsync();
                    if (range != ranges[p]) { wrong = $"packet {p}: final range {range:X}, libopus {ranges[p]:X}"; break; }
                    if (single != null)
                    {
                        wrong = Difference($"packet {p} of OpusEncoderGpu", await single.EncodePacketAsync(pcm, frame, most), want);
                        if (wrong != null) break;
                    }
                    if (p >= 2) continue;
                    await dec.DecodePacketAsync(got);   // what the decoder reads is what the encoder wrote
                    range = await dec.GetFinalRangeAsync();
                    if (range != ranges[p]) wrong = $"packet {p}: the decoder's final range is {range:X}, not {ranges[p]:X}";
                }
                if (wrong != null) failures.Add($"{name}: {wrong}");
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases} multistream encoder cases with {streams} streams, {packets} packets against libopus, {failures.Count} failures");
            True(cases == expected, $"{cases} cases, the table has {expected}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }

        static OpusMultistreamEncoderGpu Create(Accelerator acc, int rate, int channels, string layout, OpusEncoderApplication application)
        {
            if (layout == "projection") return OpusMultistreamEncoderGpu.CreateProjection(acc, rate, channels, application);
            string[] l = layout.Split(' ');
            return l[0] == "family" ? OpusMultistreamEncoderGpu.CreateSurround(acc, rate, channels, int.Parse(l[1]), application)
                : new OpusMultistreamEncoderGpu(acc, rate, channels, int.Parse(l[0]), int.Parse(l[1]), l[2].Split(',').Select(byte.Parse).ToArray(), application);
        }

        static string? Difference(string what, byte[] got, byte[] want)
        {
            int same = 0;
            while (same < got.Length && same < want.Length && got[same] == want[same]) same++;
            return same == want.Length && got.Length == want.Length ? null : $"{what}: {got.Length} bytes, libopus {want.Length}, the first {same} are the same";
        }

        static void Apply(OpusMultistreamEncoderGpu enc, OpusEncoderGpu? single, string[] setting)
        {
            if (setting[1] == "reset") { enc.Reset(); return; }
            string key = setting[1];
            int value = int.Parse(setting[2]);
            if (key.StartsWith("stream"))
            {
                int dot = key.IndexOf('.');
                if (key[(dot + 1)..] != "Complexity") throw new Exception($"a setting of one stream the test does not know: {key}");
                enc.GetStreamEncoder(int.Parse(key[6..dot])).Complexity = value;
                return;
            }
            var bandwidth = value switch { 1101 => OpusBandwidth.Narrowband, 1102 => OpusBandwidth.Mediumband, 1103 => OpusBandwidth.Wideband, 1104 => OpusBandwidth.Superwideband, _ => OpusBandwidth.Fullband };
            switch (key)
            {
                case "Bitrate": enc.Bitrate = value; if (single != null) single.Bitrate = value; break;
                case "Vbr": enc.Vbr = value != 0; if (single != null) single.Vbr = value != 0; break;
                case "VbrConstraint": enc.VbrConstraint = value != 0; break;
                case "Complexity": enc.Complexity = value; break;
                case "MaxBandwidth": enc.MaxBandwidth = bandwidth; break;
                case "Signal": enc.Signal = (OpusEncoderSignal)value; break;
                case "ForceChannels": enc.ForceChannels = value; break;
                case "PacketLossPercent": enc.PacketLossPercent = value; break;
                case "PredictionDisabled": enc.PredictionDisabled = value != 0; break;
                case "PhaseInversionDisabled": enc.PhaseInversionDisabled = value != 0; break;
                case "LsbDepth": enc.LsbDepth = value; break;
                case "InbandFec": enc.InbandFec = (OpusInbandFec)value; break;
                case "Dtx": enc.Dtx = value != 0; break;
                default: throw new Exception($"a setting the test does not know: {key}");
            }
        }
    }

    /// <summary>Layouts, families and packet sizes that libopus refuses.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task OpusMultistreamEncoderGpu_RefusesWhatLibopusRefuses()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            const OpusEncoderApplication Audio = OpusEncoderApplication.Audio;
            void Refused(string what, Func<OpusMultistreamEncoderGpu> make)
            {
                bool refused = false;
                try { using var e = make(); }
                catch (ArgumentException) { refused = true; }
                True(refused, $"{what} was taken");
            }
            Refused("more coded channels than there are", () => new OpusMultistreamEncoderGpu(acc, 48000, 2, 2, 1, new byte[] { 0, 1 }, Audio));
            Refused("a coded channel without an input", () => new OpusMultistreamEncoderGpu(acc, 48000, 3, 2, 1, new byte[] { 0, 1, 255 }, Audio));
            Refused("a channel of a stream there is not", () => new OpusMultistreamEncoderGpu(acc, 48000, 3, 1, 1, new byte[] { 0, 1, 2 }, Audio));
            Refused("a mapping that is too short", () => new OpusMultistreamEncoderGpu(acc, 48000, 3, 2, 1, new byte[] { 0, 1 }, Audio));
            Refused("three channels in family 0", () => OpusMultistreamEncoderGpu.CreateSurround(acc, 48000, 3, 0, Audio));
            Refused("nine channels of surround sound", () => OpusMultistreamEncoderGpu.CreateSurround(acc, 48000, 9, 1, Audio));
            Refused("ambisonics of five channels", () => OpusMultistreamEncoderGpu.CreateSurround(acc, 48000, 5, 2, Audio));
            Refused("family 7", () => OpusMultistreamEncoderGpu.CreateSurround(acc, 48000, 2, 7, Audio));
            Refused("a matrix for ambisonics of order 0", () => OpusMultistreamEncoderGpu.CreateProjection(acc, 48000, 1, Audio));
            Refused("a matrix for ambisonics of order 6", () => OpusMultistreamEncoderGpu.CreateProjection(acc, 48000, 49, Audio));

            using var enc = OpusMultistreamEncoderGpu.CreateSurround(acc, 48000, 6, 1, Audio);
            async Task RefusedPacket(string what, int frame, int most)
            {
                bool refused = false;
                try { await enc.EncodePacketAsync(new short[6 * 960], frame, most); }
                catch (ArgumentException) { refused = true; }
                True(refused, $"{what} was taken");
            }
            await RefusedPacket("a packet of 959 samples", 959, 4000);
            await RefusedPacket("a limit of 6 bytes for four streams", 960, 6);
            using var one = new OpusEncoderGpu(acc, 48000, 2, Audio) { Bitrate = 700000 };
            Equal(600000, one.Bitrate, "the most bits per second of a stereo stream");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

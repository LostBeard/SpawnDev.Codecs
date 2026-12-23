// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// OpusMultistreamDecoderGpu, and OpusDecoderGpu's options, against libopus 1.5.2 (fixed point) on real packets (TestData/OpusMultistream, scripts/audio/make_opus_multistream_fixtures.py):
// surround sound, separate streams, packets of several frames in the self-delimited framing, a mapping with a channel twice and a silent one, losses, mode switches; a matrix in place of the mapping; output gain, in-band
// FEC (decode_fec), phase inversion off and on, reset.

using System.IO.Compression;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string OpusMultistreamPrefix = TestDataPrefix + "OpusMultistream.";

    /// <summary>Every sample of every packet, and the range coders' final state, are libopus's.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task OpusMultistreamDecoderGpu_MatchesLibopus() => OpusCasesMatchLibopusAsync(9, name => !IsOpusOptionCase(name));

    /// <summary>Lost packets from the copies in the packets after them are libopus's (decode_fec): SILK of every rate and duration, copies of one channel only or of some frames, hybrid,
    /// changes of rate, channels and mode at the loss, several packets lost, the first packet lost.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public Task OpusDecoderGpu_InbandFec_MatchesLibopus() => OpusCasesMatchLibopusAsync(9, name => name.StartsWith("fec_"));

    /// <summary>Stereo bands with an inverted phase, which the decoder leaves out or not, a reset in CELT and hybrid frames, and losses after SILK has started again behind CELT.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public Task OpusDecoderGpu_CeltPhaseInversionAndReset_MatchLibopus() => OpusCasesMatchLibopusAsync(4, name => IsOpusOptionCase(name) && !name.StartsWith("fec_"));

    private static bool IsOpusOptionCase(string name) => name.StartsWith("fec_") || name.StartsWith("phase_") || name.StartsWith("reset_");

    private async Task OpusCasesMatchLibopusAsync(int expected, Func<string, bool> take)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            var failures = new List<string>();
            int cases = 0, packets = 0;
            long samples = 0;
            foreach (string line in System.Text.Encoding.ASCII.GetString(ReadEmbedded(OpusMultistreamPrefix + "cases.tsv")).Split('\n', StringSplitOptions.RemoveEmptyEntries))
            {
                if (line[0] == '#') continue;
                string[] r = line.TrimEnd('\r').Split('\t');
                string name = r[0];
                if (!take(name)) continue;
                int rate = int.Parse(r[1]), channels = int.Parse(r[2]), streams = int.Parse(r[3]), coupled = int.Parse(r[4]), gain = int.Parse(r[6]);
                short[]? matrix = r[5].StartsWith("matrix ") ? r[5][7..].Split(',').Select(short.Parse).ToArray() : null;
                byte[] mapping = matrix != null ? Array.Empty<byte>() : r[5].Split(',').Select(byte.Parse).ToArray();
                int each = (int)(long.Parse(r[7]) * rate / 1_000_000);
                uint[] ranges = r[8].Split(',').Select(x => Convert.ToUInt32(x, 16)).ToArray();
                int[]? pitches = r[9] == "-" ? null : r[9].Split(',').Select(int.Parse).ToArray();
                byte[] stream = ReadEmbedded(OpusMultistreamPrefix + name + ".opusp");
                using var gz = new GZipStream(new MemoryStream(ReadEmbedded(OpusMultistreamPrefix + name + ".pcm16.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                var want = new short[ms.Length / 2];
                Buffer.BlockCopy(ms.ToArray(), 0, want, 0, want.Length * 2);

                cases++;
                using var dec = matrix != null ? OpusMultistreamDecoderGpu.CreateProjection(acc, rate, channels, streams, coupled, matrix)
                    : new OpusMultistreamDecoderGpu(acc, rate, channels, streams, coupled, mapping);
                dec.OutputGainQ8 = gain;
                // one stream with the usual mapping: OpusDecoderGpu itself must say the same
                using var single = streams == 1 ? new OpusDecoderGpu(acc, rate, channels) { OutputGainQ8 = gain } : null;
                using var alonePcm = acc.Allocate1D<float>(OpusDecoderGpu.MaxSamplesPerChannel * 2);
                if (r[10] != "-")
                {
                    True(single != null && dec.PhaseInversionDisabled == (channels == 1) && single.PhaseInversionDisabled == (channels == 1), $"{name}: phase inversion unless it is set");
                    dec.PhaseInversionDisabled = single!.PhaseInversionDisabled = r[10] == "1";
                }
                string copies = "";
                int at = 0, p = 0;
                string? wrong = null;
                for (int i = 0; i < stream.Length && wrong == null; p++, packets++)
                {
                    int length = stream[i] | stream[i + 1] << 8;
                    i += 2;
                    if (length == 0xFFFD)
                    {
                        dec.Reset();
                        single?.Reset();
                        length = stream[i] | stream[i + 1] << 8;
                        i += 2;
                    }
                    // a packet; or one that is lost, for which the packet after it may have a copy
                    byte[]? packet = null, next = null;
                    int duration = each;
                    if (length == 0xFFFE)
                    {
                        duration = (stream[i] | stream[i + 1] << 8) * rate / 400;
                        i += 2;
                        next = stream.AsSpan(i + 2, stream[i] | stream[i + 1] << 8).ToArray();
                    }
                    else if (length != 0xFFFF)
                    {
                        packet = stream.AsSpan(i, length).ToArray();
                        i += length;
                        if (single != null) copies += OpusPacketParser.Parse(packet).HasLbrr ? "1" : "0";
                    }
                    float[] got = packet != null ? await dec.DecodePacketAsync(packet) : next != null ? await dec.DecodeLostAsync(duration, next) : await dec.DecodeLostAsync(duration);
                    float[]? alone = null;
                    if (single != null && next != null)
                    {
                        using var nextOnDevice = acc.Allocate1D(next);
                        int n = await single.DecodeLostAsync(duration, nextOnDevice.View, next.Length, alonePcm.View);
                        alone = await alonePcm.View.SubView(0, n * channels).CopyToHostAsync();
                    }
                    else if (single != null) alone = packet == null ? await single.DecodeLostAsync(duration) : await single.DecodePacketAsync(packet);
                    if (got.Length != duration * channels || at + got.Length > want.Length) { wrong = $"packet {p}: {got.Length} samples, libopus {duration * channels}"; break; }
                    if (dec.LastPacketSamples != duration || single != null && single.LastPacketSamples != duration) wrong = $"packet {p}: LastPacketSamples {dec.LastPacketSamples}, libopus {duration}";
                    for (int k = 0; k < got.Length && wrong == null; k++)
                    {
                        if (got[k] != want[at + k] / 32768f)
                            wrong = $"packet {p}{(packet != null ? "" : next != null ? " (lost, from the next)" : " (lost)")}, sample {k / channels} of channel {k % channels}: {got[k] * 32768}, libopus {want[at + k]}";
                        else if (alone != null && alone[k] != got[k])
                            wrong = $"packet {p}, sample {k}: OpusDecoderGpu alone says {alone[k] * 32768}, libopus {want[at + k]}";
                    }
                    at += got.Length;
                    uint range = await dec.GetFinalRangeAsync();
                    if (wrong == null && range != ranges[p]) wrong = $"packet {p}: final range {range:X}, libopus {ranges[p]:X}";
                    if (wrong == null && single != null && pitches != null && await single.GetPitchAsync() is int pitch && pitch != pitches[p]) wrong = $"packet {p}: pitch {pitch}, libopus {pitches[p]}";
                }
                if (wrong == null && single != null && copies != r[11]) wrong = $"HasLbrr {copies}, libopus {r[11]}";
                if (wrong == null && (p != ranges.Length || at != want.Length)) wrong = $"{p} packets with {at} samples, libopus {ranges.Length} with {want.Length}";
                if (wrong != null) failures.Add($"{name}: {wrong}");
                samples += at;
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases} Opus cases, {packets} packets, {samples} samples against libopus, {failures.Count} failures");
            True(cases == expected, $"{cases} cases, the table has {expected}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A copy of more samples than were lost is no use: the loss is concealed as without it, and a CELT packet has none (libopus opus_decode).</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusDecoderGpu_InbandFec_WithoutUseConceals()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            static List<byte[]> Packets(string name)
            {
                byte[] stream = ReadEmbedded(OpusMultistreamPrefix + name + ".opusp");
                var packets = new List<byte[]>();
                for (int i = 0; packets.Count < 4; i += 2 + packets[^1].Length) packets.Add(stream.AsSpan(i + 2, stream[i] | stream[i + 1] << 8).ToArray());
                return packets;
            }
            var silk = Packets("fec_silk_wb20_mono");
            var celt = Packets("phase_inversion_on_mono");
            foreach (var (what, next, samples) in new[] { ("a copy of 20 ms for 10 ms", silk[3], 480), ("a CELT packet", celt[1], 960) })
            {
                using var a = new OpusDecoderGpu(acc, 48000, 1);
                using var b = new OpusDecoderGpu(acc, 48000, 1);
                using var c = new OpusMultistreamDecoderGpu(acc, 48000, 1, 1, 0, new byte[] { 0 });
                for (int p = 0; p < 3; p++)
                {
                    await a.DecodePacketAsync(silk[p]);
                    await b.DecodePacketAsync(silk[p]);
                    await c.DecodePacketAsync(silk[p]);
                }
                float[] plain = await a.DecodeLostAsync(samples), helped = await b.DecodeLostAsync(samples, next), many = await c.DecodeLostAsync(samples, next);
                True(plain.Length == samples && plain.Any(v => v != 0), $"{what}: {plain.Length} samples");
                True(plain.AsSpan().SequenceEqual(helped) && plain.AsSpan().SequenceEqual(many), $"{what} changed the concealment");
                float[] after = await a.DecodePacketAsync(silk[3]), afterHelped = await b.DecodePacketAsync(silk[3]), afterMany = await c.DecodePacketAsync(silk[3]);
                True(after.AsSpan().SequenceEqual(afterHelped) && after.AsSpan().SequenceEqual(afterMany), $"{what} changed the packet after it");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Layouts and packets that libopus refuses are refused, and a packet that was refused leaves the decoder as it was.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task OpusMultistreamDecoderGpu_RefusesWhatLibopusRefuses()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            void Refused(string what, int channels, int streams, int coupled, params byte[] mapping)
            {
                try { using var d = new OpusMultistreamDecoderGpu(acc, 48000, channels, streams, coupled, mapping); }
                catch (ArgumentException) { return; }
                throw new Exception($"{what} was taken");
            }
            Refused("no stream", 1, 0, 0, 0);
            Refused("more stereo streams than streams", 2, 1, 2, 0, 1);
            Refused("a channel past the decoded ones", 3, 2, 1, 0, 1, 3);
            Refused("a mapping that is too short", 3, 2, 1, 0, 1);
            Refused("more than 255 decoded channels", 1, 200, 56, 0);
            foreach (int factors in new[] { 11, 13 })
            {
                bool refused = false;
                try { using var d = OpusMultistreamDecoderGpu.CreateProjection(acc, 48000, 4, 2, 1, new short[factors]); }
                catch (ArgumentException) { refused = true; }
                True(refused, $"a matrix of {factors} factors for 4 channels of 3 decoded ones was taken");
            }

            byte[] stream = ReadEmbedded(OpusMultistreamPrefix + "mapping_twice_and_silent.opusp");
            var packets = new List<byte[]>();
            for (int i = 0; packets.Count < 2; i += 2 + packets[^1].Length) packets.Add(stream.AsSpan(i + 2, stream[i] | stream[i + 1] << 8).ToArray());
            using var a = new OpusMultistreamDecoderGpu(acc, 24000, 3, 2, 1, new byte[] { 0, 1, 2 });
            using var b = new OpusMultistreamDecoderGpu(acc, 24000, 3, 2, 1, new byte[] { 0, 1, 2 });
            await a.DecodePacketAsync(packets[0]);
            await b.DecodePacketAsync(packets[0]);
            foreach (byte[] broken in new[] { new byte[] { packets[1][0] }, packets[1][..(3 + packets[1][1] + 4 * packets[1][2])] })   // too short for two streams; the first stream's packet alone
            {
                bool refused = false;
                try { await a.DecodePacketAsync(broken); }
                catch (ArgumentException) { refused = true; }
                True(refused, $"a packet of {broken.Length} bytes was taken");
            }
            float[] after = await a.DecodePacketAsync(packets[1]), clean = await b.DecodePacketAsync(packets[1]);
            True(after.AsSpan().SequenceEqual(clean), "a refused packet changed the decoder");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

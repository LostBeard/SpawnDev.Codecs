// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// OpusMultistreamDecoderGpu, and OpusDecoderGpu's output gain, against libopus 1.5.2 (fixed point) on real packets (TestData/OpusMultistream, scripts/audio/make_opus_multistream_fixtures.py):
// surround sound, separate streams, packets of several frames in the self-delimited framing, a mapping with a channel twice and a silent one, losses, mode switches.

using System.IO.Compression;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string OpusMultistreamPrefix = TestDataPrefix + "OpusMultistream.";

    /// <summary>Every sample of every packet, and the range coders' final state, are libopus's.</summary>
    [TestMethod(Timeout = 900000, Category = "NotOnWebGL")]
    public async Task OpusMultistreamDecoderGpu_MatchesLibopus()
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
                int rate = int.Parse(r[1]), channels = int.Parse(r[2]), streams = int.Parse(r[3]), coupled = int.Parse(r[4]), gain = int.Parse(r[6]);
                byte[] mapping = r[5].Split(',').Select(byte.Parse).ToArray();
                int each = (int)(long.Parse(r[7]) * rate / 1_000_000);
                uint[] ranges = r[8].Split(',').Select(x => Convert.ToUInt32(x, 16)).ToArray();
                byte[] stream = ReadEmbedded(OpusMultistreamPrefix + name + ".opusp");
                using var gz = new GZipStream(new MemoryStream(ReadEmbedded(OpusMultistreamPrefix + name + ".pcm16.gz")), CompressionMode.Decompress);
                using var ms = new MemoryStream();
                gz.CopyTo(ms);
                var want = new short[ms.Length / 2];
                Buffer.BlockCopy(ms.ToArray(), 0, want, 0, want.Length * 2);

                cases++;
                using var dec = new OpusMultistreamDecoderGpu(acc, rate, channels, streams, coupled, mapping) { OutputGainQ8 = gain };
                // one stream with the usual mapping: OpusDecoderGpu itself must say the same
                using var single = streams == 1 ? new OpusDecoderGpu(acc, rate, channels) { OutputGainQ8 = gain } : null;
                int at = 0, p = 0;
                string? wrong = null;
                for (int i = 0; i < stream.Length && wrong == null; p++, packets++)
                {
                    int length = stream[i] | stream[i + 1] << 8;
                    i += 2;
                    byte[]? packet = length == 0xFFFF ? null : stream.AsSpan(i, length).ToArray();
                    if (packet != null) i += length;
                    float[] got = packet == null ? await dec.DecodeLostAsync(each) : await dec.DecodePacketAsync(packet);
                    float[]? alone = single == null ? null : packet == null ? await single.DecodeLostAsync(each) : await single.DecodePacketAsync(packet);
                    if (got.Length != each * channels || at + got.Length > want.Length) { wrong = $"packet {p}: {got.Length} samples, libopus {each * channels}"; break; }
                    for (int k = 0; k < got.Length && wrong == null; k++)
                    {
                        if (got[k] != want[at + k] / 32768f)
                            wrong = $"packet {p}{(packet == null ? " (lost)" : "")}, sample {k / channels} of channel {k % channels}: {got[k] * 32768}, libopus {want[at + k]}";
                        else if (alone != null && alone[k] != got[k])
                            wrong = $"packet {p}, sample {k}: OpusDecoderGpu alone says {alone[k] * 32768}, libopus {want[at + k]}";
                    }
                    at += got.Length;
                    uint range = await dec.GetFinalRangeAsync();
                    if (wrong == null && range != ranges[p]) wrong = $"packet {p}: final range {range:X}, libopus {ranges[p]:X}";
                }
                if (wrong == null && (p != ranges.Length || at != want.Length)) wrong = $"{p} packets with {at} samples, libopus {ranges.Length} with {want.Length}";
                if (wrong != null) failures.Add($"{name}: {wrong}");
                samples += at;
            }
            Console.WriteLine($"[report] {acc.AcceleratorType}: {cases} multistream cases, {packets} packets, {samples} samples against libopus, {failures.Count} failures");
            True(cases == 7, $"{cases} cases, the table has 7");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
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

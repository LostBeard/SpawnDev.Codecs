// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VorbisEncoderSetup against libvorbis 1.3.7: the identification and the setup header of 346 settings (TestData/Vorbis/libvorbis_headers.gz, scripts/audio/make_vorbis_header_fixtures.py). The
// setup header has every codebook, floor and residue that a setting takes, so equal bytes mean the same choice of all of them.

using System.Globalization;
using System.IO.Compression;
using SpawnDev.Codecs.Audio.Vorbis;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>8 to 192 kHz, 1 to 8 channels, qualities -1 to 10, bitrates held and not, lowpass and impulse noise: the headers are libvorbis's, byte for byte.</summary>
    [TestMethod(Category = "CpuOnly")]
    public void VorbisEncoderSetup_Headers_AreLibvorbiss()
    {
        CpuOnlyTest();
        using var unpacked = new MemoryStream();
        using (var gz = new GZipStream(new MemoryStream(ReadEmbedded(TestDataPrefix + "Vorbis.libvorbis_headers.gz")), CompressionMode.Decompress)) gz.CopyTo(unpacked);
        unpacked.Position = 0;
        using var r = new BinaryReader(unpacked);
        int cases = r.ReadInt32();
        var failures = new List<string>();
        for (int k = 0; k < cases; k++)
        {
            string line = System.Text.Encoding.UTF8.GetString(r.ReadBytes(r.ReadInt32()));
            byte[] identification = r.ReadBytes(r.ReadInt32()), setup = r.ReadBytes(r.ReadInt32());
            var s = line.Split(' ').Select(x => x.Split('=')).ToDictionary(x => x[0], x => double.Parse(x[1], CultureInfo.InvariantCulture));
            int? Rate(string name) => s.TryGetValue(name, out double v) ? (int)v : null;
            try
            {
                var got = new VorbisEncoderSetup((int)s["rate"], (int)s["channels"], new VorbisEncodeOptions
                {
                    Quality = s.TryGetValue("quality", out double q) ? (float)(q / 10.0) : .3f, Bitrate = Rate("bitrate"), MinBitrate = Rate("min"), MaxBitrate = Rate("max"),
                    // ffmpeg lets libvorbis hold the rate only if there is a limit
                    ManageBitrate = s.ContainsKey("min") || s.ContainsKey("max"),
                    LowpassKHz = s.TryGetValue("lowpass", out double hz) ? hz / 1000 : null, ImpulseNoiseTune = s.GetValueOrDefault("impulse"),
                });
                string? wrong = Differs("identification", got.IdentificationPacket(), identification) ?? Differs("setup", got.SetupPacket(), setup);
                if (wrong != null) failures.Add($"{line}: {wrong}");
            }
            catch (Exception e) { failures.Add($"{line}: {e.GetType().Name}: {e.Message}"); }
        }
        Console.WriteLine($"[report] {cases} settings of the Vorbis encoder against libvorbis, {failures.Count} failures");
        True(cases == 346, $"{cases} settings");
        True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));

        static string? Differs(string what, byte[] got, byte[] want)
        {
            if (got.AsSpan().SequenceEqual(want)) return null;
            int at = got.AsSpan().CommonPrefixLength(want);
            return $"the {what} header has {got.Length} bytes, libvorbis's {want.Length}; first difference at byte {at}";
        }
    }
}

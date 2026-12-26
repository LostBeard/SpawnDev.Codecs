// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Mp4Demuxer (Container/Mp4): the samples it reads equal the ones that Av1Packets' own AV1 reader returned while it had one
// (their SHA-256 is held here; the decoder matches libaom on every picture of these files), and the timing fields it adds are
// consistent: decode times are the running sum of the durations, every duration is positive, and the track's timescale and
// size are read.

using SpawnDev.Codecs.Container.Mp4;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    [TestMethod(Category = "CpuOnly")]
    public void Mp4Demuxer_SvtAv1Clips_SamplesEqualAv1PacketsAndTimingIsConsistent()
    {
        foreach (var (clip, bytes, digest) in new[] { ("cartoon_512x384_16f_crf24", 68401, "68C1995588D43AA6"), ("cartoon_512x384_16f_lossless", 562740, "904600453F5D7311") })
        {
            byte[] file = ReadEmbedded(Av1VectorPrefix + "svt." + clip + ".mp4");
            var tracks = Mp4Demuxer.Read(file);
            var video = tracks.Single(t => t.Handler == "vide");
            Equal("av01", video.SampleEntry);
            True(video.SampleEntryBoxes.ContainsKey("av1C"), $"{clip}: no av1C");
            Equal(512, video.Width);
            Equal(384, video.Height);
            True(video.Timescale > 0, $"{clip}: timescale {video.Timescale}");
            // Av1Packets returns the av1C configuration OBUs first, then the samples
            byte[] all = Av1Packets.ReadFile(file).SelectMany(p => p).ToArray();
            Equal((bytes, digest), (all.Length, Convert.ToHexString(System.Security.Cryptography.SHA256.HashData(all))[..16]), $"{clip}: the packets in a row");
            var reference = Av1Packets.ReadFile(file).Skip(1).ToList();
            Equal(reference.Count, video.Samples.Count);
            Equal(16, video.Samples.Count);
            long time = video.Samples[0].DecodeTime;
            for (int i = 0; i < reference.Count; i++)
            {
                var s = video.Samples[i];
                True(s.Data.AsSpan().SequenceEqual(reference[i]), $"{clip} sample {i}: bytes differ from Av1Packets");
                True(s.Duration > 0, $"{clip} sample {i}: duration {s.Duration}");
                Equal(time, s.DecodeTime);
                time += s.Duration;
            }
        }
    }
}

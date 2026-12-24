// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 packets (temporal units) from a container: IVF (FourCC AV01), WebM / Matroska (V_AV1) and MP4 (an 'av01' track;
// plain sample tables or fragmented moof / trun). Container metadata only: each packet is the stored bytes. The
// configuration OBUs of the codec configuration (av1C: the sequence header) come first as their own packet, so a file
// whose first sample omits the sequence header still decodes.

using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;
using SpawnDev.Codecs.Container.Mp4;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Reads the AV1 packets of an IVF, WebM / Matroska or MP4 file.</summary>
public static class Av1Packets
{
    /// <summary>The file's AV1 packets in decode order (the av1C configuration OBUs first when the container has them).</summary>
    public static IEnumerable<byte[]> ReadFile(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        if (file.Length >= 4 && file[0] == (byte)'D' && file[1] == (byte)'K' && file[2] == (byte)'I' && file[3] == (byte)'F')
        {
            var header = IvfReader.ParseHeader(file);
            if (header.FourCc != "AV01") throw new InvalidDataException($"IVF FourCC {header.FourCc} is not AV01.");
            foreach (var f in IvfReader.EnumerateFrames(file)) yield return f.Data.ToArray();
            yield break;
        }
        if (file.Length >= 4 && file[0] == 0x1A && file[1] == 0x45 && file[2] == 0xDF && file[3] == 0xA3)
        {
            var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
            var track = mkv.Tracks.FirstOrDefault(t => t.CodecId == "V_AV1")
                ?? throw new InvalidDataException("No V_AV1 track in the file.");
            var config = ConfigObus(track.CodecPrivate);
            if (config != null) yield return config;
            foreach (var f in mkv.Frames)
                if (f.TrackNumber == track.TrackNumber) yield return f.Data;
            yield break;
        }
        if (file.Length >= 8 && file[4] == (byte)'f' && file[5] == (byte)'t' && file[6] == (byte)'y' && file[7] == (byte)'p')
        {
            var track = Mp4Demuxer.Read(file).FirstOrDefault(t => t.SampleEntry == "av01") ?? throw new InvalidDataException("MP4: no av01 track.");
            if (ConfigObus(track.SampleEntryBoxes.GetValueOrDefault("av1C")) is { } head) yield return head;
            foreach (var sample in track.Samples) yield return sample.Data;
            yield break;
        }
        throw new InvalidDataException("Not an IVF, WebM / Matroska or MP4 file.");
    }

    /// <summary>The configOBUs of an AV1CodecConfigurationRecord (av1C, 4 bytes then the OBUs), or null.</summary>
    internal static byte[]? ConfigObus(byte[]? av1C)
        => av1C == null || av1C.Length <= 4 ? null : av1C.AsSpan(4).ToArray();
}

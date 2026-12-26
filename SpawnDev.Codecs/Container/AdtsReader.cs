// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AAC in ADTS (.aac files): every frame has a header of 7 bytes, or 9 with a checksum (ISO/IEC 13818-7, 6.2; 14496-3, 1.A.2). The frames only, for another decoder: AAC does not decode here.

using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Container;

/// <summary>Takes ADTS files apart.</summary>
internal static class AdtsReader
{
    private static readonly int[] Rates = [96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350];

    /// <summary>Whether a frame begins at <paramref name="at"/>: 12 bits of 1, and layer 0, which MPEG audio has not.</summary>
    public static bool IsFrame(ReadOnlySpan<byte> file, int at) => at + 7 <= file.Length && file[at] == 0xFF && (file[at + 1] & 0xF6) == 0xF0;

    /// <summary>The frames from <paramref name="at"/> on, with the AudioSpecificConfig that their headers stand for.</summary>
    public static UndecodedAudio Read(byte[] file, int at)
    {
        int type = 0, rateIndex = 0, layout = 0;
        long time = 0;
        var packets = new List<UndecodedAudioPacket>();
        while (at < file.Length)
        {
            var h = file.AsSpan(at);
            int size = IsFrame(file, at) ? (h[3] & 3) << 11 | h[4] << 3 | h[5] >> 5 : 0, head = size > 0 && (h[1] & 1) == 0 ? 9 : 7;
            if (size <= head || size > h.Length)
            {
                at++;   // other data, or a frame that is cut off
                continue;
            }
            if (packets.Count == 0) (type, rateIndex, layout) = ((h[2] >> 6) + 1, h[2] >> 2 & 15, (h[2] & 1) << 2 | h[3] >> 6);
            int samples = 1024 * ((h[6] & 3) + 1);
            packets.Add(new UndecodedAudioPacket(h[head..size].ToArray(), time, samples));
            time += samples;
            at += size;
        }
        if (packets.Count == 0 || rateIndex >= Rates.Length) throw new InvalidDataException("AAC (ADTS) without a whole frame.");
        // 5 bits of the object type, 4 of the rate, 4 of the channels: 1 to 6 as they are, 7 is eight; 0 is told in the frames
        byte[] config = [(byte)(type << 3 | rateIndex >> 1), (byte)(rateIndex << 7 | layout << 3)];
        return new UndecodedAudio("aac", config, Rates[rateIndex], layout == 7 ? 8 : layout, Rates[rateIndex], 0, packets);
    }
}

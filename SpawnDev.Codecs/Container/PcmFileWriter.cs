// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The headers of sound files: WAV (RIFF, RIFX), Wave64, AIFF and AIFC, AU, CAF with samples as they are or in ADPCM; what stands in front of the samples. SoundFileEncoderGpu has the samples from an accelerator.
//
// Written from the formats' public descriptions (see PcmFileReader and CafReader), and compared with the files ffmpeg 8.1 writes (measured as a black box, 2026-12-24): the same bytes for WAV, AIFF,
// AIFC and AU, but for the speakers of an AIFF file with more than two channels, for which ffmpeg writes a number of Apple's and this the bits. A Wave64 chunk's size does not count what fills it to 8 bytes, as Sony's description says (ffmpeg counts it).

using System.Buffers.Binary;
using System.Text;
using SpawnDev.Codecs.Audio;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Container;

/// <summary>Writes the headers of sound files.</summary>
internal static class PcmFileWriter
{
    /// <summary>Bytes in one order.</summary>
    private sealed class Bytes(bool big)
    {
        private readonly List<byte> _all = [];

        public int Count => _all.Count;

        public Bytes Text(string ascii) { _all.AddRange(Encoding.ASCII.GetBytes(ascii)); return this; }

        public Bytes Raw(ReadOnlySpan<byte> bytes) { _all.AddRange(bytes); return this; }

        public Bytes Number(ulong value, int size)
        {
            for (int k = 0; k < size; k++) _all.Add((byte)(value >> 8 * (big ? size - 1 - k : k)));
            return this;
        }

        public Bytes U16(int value) => Number((ulong)value, 2);

        public Bytes U32(long value) => Number((ulong)value, 4);

        public Bytes U64(long value) => Number((ulong)value, 8);

        public byte[] ToArray() => [.. _all];
    }

    /// <summary>The bytes in front of <paramref name="data"/> bytes of samples. Behind them comes <see cref="Padding"/>.</summary>
    public static byte[] Header(SoundFileKind kind, PcmSampleFormat format, long data, int rate, int channels, uint mask) => kind switch
    {
        SoundFileKind.Wav => Wav(format, data, rate, channels, mask),
        SoundFileKind.Wave64 => Wave64(format, data, rate, channels, mask),
        SoundFileKind.Aiff => Aiff(format, data, rate, channels, mask),
        SoundFileKind.Au => Au(format, data, rate, channels),
        _ => Caf(format, data, rate, channels, mask),
    };

    /// <summary>The same for <paramref name="data"/> bytes of ADPCM with <paramref name="frames"/> samples of each channel.</summary>
    public static byte[] Header(SoundFileKind kind, AdpcmLayout layout, long data, long frames, int rate, int channels, uint mask)
    {
        int each = layout.SamplesIn(layout.BlockBytes, channels);
        if (kind is SoundFileKind.Wav or SoundFileKind.Wave64)
        {
            bool microsoft = layout.Kind == AdpcmKind.Microsoft;
            // behind a WAVEFORMATEX the samples of a block, and Microsoft's coefficients
            var b = new Bytes(false).U16(microsoft ? 2 : 0x11).U16(channels).U32(rate).U32((long)rate * layout.BlockBytes / each).U16(layout.BlockBytes).U16(layout.Bits)
                .U16(microsoft ? 4 + 2 * layout.Coefficients.Length : 2).U16(each);
            if (microsoft) b.U16(layout.Coefficients.Length / 2);
            foreach (int k in layout.Coefficients) b.U16(k);
            return kind == SoundFileKind.Wav ? Wav(b.ToArray(), false, frames, data) : Wave64(b.ToArray(), frames, data);
        }
        // Apple's: a file's "sample" is a packet
        return kind == SoundFileKind.Aiff ? Aiff("ima4", layout.Bits, data / layout.BlockBytes, data, rate, channels, mask)
            : Caf("ima4", 0, layout.BlockBytes, each, 0, frames, data, rate, channels, mask);
    }

    /// <summary>How many zeros follow the samples: chunks begin at an even byte, Wave64's at a multiple of 8.</summary>
    public static int Padding(SoundFileKind kind, long data) => kind switch
    {
        SoundFileKind.Wav or SoundFileKind.Aiff => (int)(data & 1),
        SoundFileKind.Wave64 => (int)(-data & 7),
        _ => 0,
    };

    /// <summary>The speakers of a sound whose maker names none, in the order of a WAVE file: mono, stereo, 3.0, quadraphonic, 5.0, 5.1, 6.1, 7.1; none for others.</summary>
    public static uint DefaultMask(int channels) => channels switch { 1 => 0x4, 2 => 0x3, 3 => 0x7, 4 => 0x33, 5 => 0x37, 6 => 0x3F, 7 => 0x70F, 8 => 0x63F, _ => 0 };

    /// <summary>
    /// A WAVEFORMATEX; an extensible one, which has the speakers, for more than two channels, other speakers than usual, or samples that the plain one does not know.
    /// </summary>
    private static byte[] WaveFormat(PcmSampleFormat f, int rate, int channels, uint mask)
    {
        int tag = f.Law == 1 ? 6 : f.Law == 2 ? 7 : f.IsFloat != 0 ? 3 : 1, align = f.Bytes * channels;
        bool extensible = channels > 2 || mask != DefaultMask(channels) || tag == 1 && f.Bytes > 2;
        var b = new Bytes(f.BigEndian != 0).U16(extensible ? 0xFFFE : tag).U16(channels).U32(rate).U32((long)rate * align).U16(align).U16(8 * f.Bytes);
        if (extensible)
            b.U16(22).U16(8 * f.Bytes).U32(mask).U32(tag).U16(0).U16(0x10).Raw([0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
        else if (tag != 1) b.U16(0);
        return b.ToArray();
    }

    private static byte[] Wav(PcmSampleFormat f, long data, int rate, int channels, uint mask)
    {
        bool fact = f.Law != 0 || f.IsFloat != 0;
        return Wav(WaveFormat(f, rate, channels, mask), f.BigEndian != 0, fact ? data / (f.Bytes * channels) : -1, data);
    }

    /// <summary>With <paramref name="frames"/> of 0 or more in a "fact" chunk.</summary>
    private static byte[] Wav(byte[] format, bool big, long frames, long data)
    {
        bool fact = frames >= 0;
        long size = 4 + 8 + format.Length + (fact ? 12 : 0) + 8 + data + (data & 1);
        if (size > uint.MaxValue) throw new NotSupportedException("A WAV file holds 4 GB; Wave64 and CAF hold more.");
        var b = new Bytes(big).Text(big ? "RIFX" : "RIFF").U32(size).Text("WAVEfmt ").U32(format.Length).Raw(format);
        if (fact) b.Text("fact").U32(4).U32(frames);
        return b.Text("data").U32(data).ToArray();
    }

    private static byte[] Wave64(PcmSampleFormat f, long data, int rate, int channels, uint mask) =>
        Wave64(WaveFormat(f, rate, channels, mask), f.Law != 0 || f.IsFloat != 0 ? data / (f.Bytes * channels) : -1, data);

    private static byte[] Wave64(byte[] format, long frames, long data)
    {
        ReadOnlySpan<byte> riff = [0x72, 0x69, 0x66, 0x66, 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00];
        ReadOnlySpan<byte> rest = [0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A];
        bool fact = frames >= 0;
        int filled = format.Length + 7 & ~7;
        long size = 40 + 24 + filled + (fact ? 32 : 0) + 24 + data + Padding(SoundFileKind.Wave64, data);
        var b = new Bytes(false).Raw(riff).U64(size).Text("wave").Raw(rest).Text("fmt ").Raw(rest).U64(24 + format.Length).Raw(format).Raw(new byte[filled - format.Length]);
        if (fact) b.Text("fact").Raw(rest).U64(32).U64(frames);
        return b.Text("data").Raw(rest).U64(24 + data).ToArray();
    }

    /// <summary>AIFF has big-endian integers; everything else needs AIFC, which names it.</summary>
    private static byte[] Aiff(PcmSampleFormat f, long data, int rate, int channels, uint mask)
    {
        string? kind = f.Law == 1 ? "alaw" : f.Law == 2 ? "ulaw" : f.IsFloat != 0 ? (f.Bytes == 4 ? "fl32" : "fl64") : f.BigEndian == 0 && f.Bytes > 1 ? "sowt" : null;
        return Aiff(kind, 8 * f.Bytes, data / (f.Bytes * channels), data, rate, channels, mask);
    }

    private static byte[] Aiff(string? kind, int bits, long frames, long data, int rate, int channels, uint mask)
    {
        if (channels > short.MaxValue) throw new NotSupportedException($"AIFF with {channels} channels.");
        bool speakers = mask != 0 && (channels > 2 || mask != DefaultMask(channels));
        long size = 4 + (kind != null ? 12 + 8 + 24 : 8 + 18) + (speakers ? 20 : 0) + 16 + data + (data & 1);
        if (size > uint.MaxValue) throw new NotSupportedException("An AIFF file holds 4 GB; Wave64 and CAF hold more.");
        var b = new Bytes(true).Text("FORM").U32(size).Text(kind != null ? "AIFC" : "AIFF");
        if (kind != null) b.Text("FVER").U32(4).U32(0xA2805140);
        if (speakers) b.Text("CHAN").U32(12).U32(1 << 16).U32(mask).U32(0);   // Apple's layout by WAVE's bits, as in CAF
        // the rate as an 80-bit float: the exponent, then the number with its first bit at the top
        int zeros = System.Numerics.BitOperations.LeadingZeroCount((ulong)rate);
        b.Text("COMM").U32(kind != null ? 24 : 18).U16(channels).U32(frames).U16(bits).U16(16383 + 63 - zeros).Number((ulong)rate << zeros, 8);
        if (kind != null) b.Text(kind).U16(0);   // no name
        return b.Text("SSND").U32(8 + data).U32(0).U32(0).ToArray();
    }

    private static byte[] Au(PcmSampleFormat f, long data, int rate, int channels)
    {
        int encoding = f.Law == 1 ? 27 : f.Law == 2 ? 1 : f.IsFloat != 0 ? (f.Bytes == 4 ? 6 : 7) : f.Bytes + 1;
        // a size that has no room there is unknown: the samples go on to the end of the file
        return new Bytes(true).Text(".snd").U32(32).U32(data < uint.MaxValue ? data : uint.MaxValue).U32(encoding).U32(rate).U32(channels).U64(0).ToArray();
    }

    private static byte[] Caf(PcmSampleFormat f, long data, int rate, int channels, uint mask)
    {
        string kind = f.Law == 1 ? "alaw" : f.Law == 2 ? "ulaw" : "lpcm";
        int flags = f.Law != 0 ? 0 : (f.IsFloat != 0 ? 1 : 0) | (f.BigEndian == 0 && f.Bytes > 1 ? 2 : 0);
        return Caf(kind, flags, f.Bytes * channels, 1, 8 * f.Bytes, data / (f.Bytes * channels), data, rate, channels, mask);
    }

    private static byte[] Caf(string kind, int flags, int packet, int each, int bits, long frames, long data, int rate, int channels, uint mask)
    {
        var b = new Bytes(true).Text("caff").U16(1).U16(0).Text("desc").U64(32).U64(BitConverter.DoubleToInt64Bits(rate)).Text(kind).U32(flags).U32(packet).U32(each).U32(channels).U32(bits);
        // the speakers: Apple's names for mono and stereo, else the bits, which are WAVE's
        long layout = channels == 1 && mask == 4 ? 100 << 16 | 1 : channels == 2 && mask == 3 ? 101 << 16 | 2 : 1 << 16;
        if (mask != 0) b.Text("chan").U64(12).U32(layout).U32(layout == 1 << 16 ? mask : 0).U32(0);
        // how much of the last packet plays
        if (each > 1) b.Text("pakt").U64(24).U64(data / packet).U64(frames).U32(0).U32(data / packet * each - frames);
        return b.Text("data").U64(4 + data).U32(0).ToArray();
    }
}

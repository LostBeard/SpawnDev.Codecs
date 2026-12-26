// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Files of samples without compression, with ADPCM or with a codec of telephones: WAV (RIFF, RIFX, RF64, BW64), Wave64, AIFF and AIFC, AU. The headers only: where the samples are and how they are stored; an accelerator makes
// floats of them (SoundLoaderGpu). A WAV file with MP3 in it gives an MP3 track.
//
// Written from the formats' public descriptions (Multimedia Programming Interface and Data Specifications 1.0, EBU Tech 3306, ITU-R BS.2088, Sony's Wave64, Audio Interchange File Format 1.3 and the
// AIFF-C draft, Sun's audio file format) and from what ffmpeg 8.1 plays (measured as a black box, 2026-12-23):
//   The first chunk of samples counts, wherever the format's chunk is. A size that is 0, unknown or larger than the file means: up to its end. Part of a sample at the end is left out.
//   AIFF's number of samples does not count, only the size of its chunk.
//   A last block of ADPCM that is cut off plays as far as it goes.
//   WAV samples of 24 bits in 4 bytes, without the extensible header, are floats with a full scale of 2^23: only Cool Edit wrote such files.
// Where ffmpeg does not do what the format's description says, the description counts: with the extensible header 24 valid bits in 4 bytes are integers at the top of 32 bits (ffmpeg takes them
// for those floats too, and plays noise); the samples of RIFX have the most significant byte first (it reads them the other way round); AIFC's sowt has as many bits as COMM says (it always
// reads 16), and 42ni and 23ni are integers with the least significant byte first (it does not know them); a WAV file's fact chunk says how many samples of the last block of ADPCM play (it plays
// what fills the block too); Microsoft's ADPCM has the coefficients that the file lists (it knows only the usual seven pairs), and both kinds in WAV any number of channels;
// WAV format 0x65 is G.722 (RFC 2361; it takes it for G.726).

using System.Buffers.Binary;
using System.Text;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Container;

/// <summary>Reads the headers of WAV, Wave64, AIFF and AU files.</summary>
internal static class PcmFileReader
{
    private static bool Has(byte[] file, int at, ReadOnlySpan<byte> what) => file.AsSpan(Math.Min(at, file.Length)).StartsWith(what);

    // Wave64's names are GUIDs: the four letters and these
    private static ReadOnlySpan<byte> RiffGuid => [0x72, 0x69, 0x66, 0x66, 0x2E, 0x91, 0xCF, 0x11, 0xA5, 0xD6, 0x28, 0xDB, 0x04, 0xC1, 0x00, 0x00];
    private static ReadOnlySpan<byte> Wave64Guid => [0xF3, 0xAC, 0xD3, 0x11, 0x8C, 0xD1, 0x00, 0xC0, 0x4F, 0x8E, 0xDB, 0x8A];

    /// <summary>The file's track, or null if it is none of these.</summary>
    public static SoundTrack? Read(byte[] file)
    {
        if (Has(file, 8, "WAVE"u8) && (Has(file, 0, "RIFF"u8) || Has(file, 0, "RIFX"u8) || Has(file, 0, "RF64"u8) || Has(file, 0, "BW64"u8))) return Wav(file);
        if (Has(file, 0, RiffGuid) && Has(file, 24, "wave"u8)) return Wave64(file);
        if (Has(file, 0, "FORM"u8) && (Has(file, 8, "AIFF"u8) || Has(file, 8, "AIFC"u8))) return Aiff(file);
        if (Has(file, 0, ".snd"u8)) return Au(file);
        return null;
    }

    private static SoundTrack Wav(byte[] file)
    {
        bool big = file[3] == (byte)'X', long64 = file[0] != (byte)'R' || file[1] == (byte)'F';   // RIFX; RF64, BW64
        uint U32(int at) => big ? BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(at)) : BinaryPrimitives.ReadUInt32LittleEndian(file.AsSpan(at));
        long size64 = 0, samples = 0;
        ReadOnlyMemory<byte> format = default;
        (int At, int Size)? data = null;
        long at = 12;
        while (at + 8 <= file.Length && (data == null || format.IsEmpty))
        {
            int body = (int)at + 8;
            long size = U32((int)at + 4);
            if (long64 && Has(file, (int)at, "ds64"u8) && body + 16 <= file.Length) size64 = BinaryPrimitives.ReadInt64LittleEndian(file.AsSpan(body + 8));
            if (Has(file, (int)at, "data"u8))
            {
                if (long64 && size == uint.MaxValue) size = size64;
                if (size <= 0 || size > file.Length - body) size = file.Length - body;
                data ??= (body, (int)size);
            }
            else if (Has(file, (int)at, "fmt "u8) && size >= 14 && body + size <= file.Length) format = file.AsMemory(body, (int)size);
            else if (Has(file, (int)at, "fact"u8) && size >= 4 && body + 4 <= file.Length) samples = U32(body);
            at = body + size + (size & 1);
        }
        if (format.IsEmpty) throw new InvalidDataException("WAV without a format chunk.");
        return WavTrack(file, data ?? throw new InvalidDataException("WAV without samples."), format.Span, big, samples);
    }

    private static SoundTrack Wave64(byte[] file)
    {
        ReadOnlyMemory<byte> format = default;
        (int At, int Size)? data = null;
        long at = 40, samples = 0;
        while (at + 24 <= file.Length && (data == null || format.IsEmpty))
        {
            int body = (int)at + 24;
            long size = BinaryPrimitives.ReadInt64LittleEndian(file.AsSpan((int)at + 16)) - 24;   // its size counts the header
            bool wave = Has(file, (int)at + 4, Wave64Guid), known = size > 0 && size <= file.Length - body;
            if (!known) size = file.Length - body;
            if (wave && Has(file, (int)at, "data"u8)) data ??= (body, (int)size);
            else if (!known) break;
            else if (wave && Has(file, (int)at, "fmt "u8) && size >= 14) format = file.AsMemory(body, (int)size);
            else if (wave && Has(file, (int)at, "fact"u8) && size >= 8) samples = BinaryPrimitives.ReadInt64LittleEndian(file.AsSpan(body));
            at = body + (size + 7 & ~7L);
        }
        if (format.IsEmpty) throw new InvalidDataException("Wave64 without a format chunk.");
        return WavTrack(file, data ?? throw new InvalidDataException("Wave64 without samples."), format.Span, false, samples);
    }

    private static SoundTrack WavTrack(byte[] file, (int At, int Size) data, ReadOnlySpan<byte> format, bool big, long samples) =>
        WavSound(format, big, [file.AsSpan(data.At, data.Size).ToArray()], samples)
        ?? throw new NotSupportedException($"WAV with format 0x{U16(format, 0, big):X4} and {(format.Length >= 16 ? U16(format, 14, big) : 8)} bits a sample: PCM, floating point, A-law, mu-law, ADPCM, G.722, G.726, GSM and MP3 load.");

    private static int U16(ReadOnlySpan<byte> f, int at, bool big) => big ? BinaryPrimitives.ReadUInt16BigEndian(f[at..]) : BinaryPrimitives.ReadUInt16LittleEndian(f[at..]);

    /// <summary>The sound in <paramref name="packets"/> whose format a WAVEFORMATEX describes, as WAV files and Matroska's A_MS/ACM have it; null if it does not decode here.</summary>
    /// <param name="samples">How many of each channel the file says there are; 0: it does not.</param>
    public static SoundTrack? WavSound(ReadOnlySpan<byte> format, bool big, IReadOnlyList<byte[]> packets, long samples)
    {
        if (format.Length < 14) return null;
        int tag = U16(format, 0, big), channels = U16(format, 2, big), align = U16(format, 12, big), bits = format.Length >= 16 ? U16(format, 14, big) : 8;
        int rate = big ? BinaryPrimitives.ReadInt32BigEndian(format[4..]) : BinaryPrimitives.ReadInt32LittleEndian(format[4..]);
        bool extensible = tag == 0xFFFE && format.Length >= 40;
        if (extensible) tag = U16(format, 24, big) | U16(format, 26, big);   // the GUID's first number has 32 bits, in the file's order
        int bytes = (bits + 7) / 8;
        PcmSampleFormat? pcm = tag switch
        {
            1 when !extensible && bits == 24 && align == 4 * channels => new PcmSampleFormat { Bytes = 4, IsFloat = 1, Exponent = 23 },
            1 when bytes is 1 or 2 or 3 or 4 or 8 => new PcmSampleFormat { Bytes = bytes },
            3 when bits is 32 or 64 => new PcmSampleFormat { Bytes = bytes, IsFloat = 1 },
            6 => new PcmSampleFormat { Bytes = 1, Law = 1 },
            7 => new PcmSampleFormat { Bytes = 1, Law = 2 },
            _ => null,
        };
        if (tag is 0x55 or 0x50) return new SoundTrack(SoundCodec.Mp3, null, packets, rate, channels);
        if (rate <= 0 || channels == 0) throw new InvalidDataException($"A sound of {channels} channels at {rate} Hz.");
        if (tag is 2 or 0x11 or 0x61 or 0x62 or 0x69)
        {
            var pairs = new List<int>();
            // behind the size of what follows: samples a block, the number of pairs, the pairs
            if (tag == 2 && format.Length >= 22)
                for (int k = 0; k < 2 * U16(format, 20, big) && 24 + 2 * k <= format.Length; k++) pairs.Add((short)U16(format, 22 + 2 * k, big));
            if ((pairs.Count & 1) != 0) pairs.RemoveAt(pairs.Count - 1);
            var kind = tag switch { 2 => AdpcmKind.Microsoft, 0x61 => AdpcmKind.DuckDk4, 0x62 => AdpcmKind.DuckDk3, 0x69 => AdpcmKind.ImaXbox, _ => AdpcmKind.Ima };
            var layout = new AdpcmLayout(kind, tag is 0x61 or 0x62 ? 4 : bits, align, [.. pairs]);   // Duck's files say 16 bits, which is what plays
            if (big || !layout.IsValid(channels)) return null;
            // the file's number counts if it leaves out nothing but the rest of the last block
            long stored = packets.Sum(p => (long)p.Length), rest = layout.SamplesIn((int)(stored % align), channels), each = layout.SamplesIn(align, channels), all = stored / align * each + rest;
            return new SoundTrack(SoundCodec.Adpcm, null, packets, rate, channels) { Adpcm = layout, Length = samples > 0 && samples <= all && all - samples < each + rest ? samples : -1 };
        }
        TelephoneLayout? telephone = tag switch
        {
            0x10 or 0x17 when bits == 4 => new(TelephoneKind.Dialogic),
            0x20 when bits == 4 => new(TelephoneKind.Yamaha),
            0x200 when bits == 4 => new(TelephoneKind.Creative),
            0x31 or 0x32 when align == 65 => new(TelephoneKind.GsmMicrosoft),
            0x14 or 0x40 or 0x44 or 0x45 or 0x64 => new(TelephoneKind.G726, bits is >= 2 and <= 5 ? bits : PerSample(format, big, rate)),
            0x65 or 0x28F => new(TelephoneKind.G722),
            _ => null,
        };
        if (telephone != null)
        {
            if (!telephone.IsValid(channels)) return null;
            // the file's number counts if it leaves out nothing but part of a block, or of the bytes that round off the chunk
            long stored = packets.Sum(p => (long)p.Length), all = telephone.SamplesIn(stored, channels), block = Math.Max(telephone.SamplesIn(Math.Max(align, 2), channels), telephone.Unit(channels).Samples);
            return new SoundTrack(SoundCodec.Telephone, null, packets, rate, channels) { Telephone = telephone, Length = samples > 0 && samples <= all && all - samples < 2 * block ? samples : -1 };
        }
        if (pcm is not { } known) return null;
        known.BigEndian = big ? 1 : 0;
        return new SoundTrack(SoundCodec.Pcm, null, packets, rate, channels) { Pcm = known };
    }

    /// <summary>The bits a sample by the bytes a second.</summary>
    private static int PerSample(ReadOnlySpan<byte> format, bool big, int rate)
        => (int)Math.Round((big ? BinaryPrimitives.ReadUInt32BigEndian(format[8..]) : BinaryPrimitives.ReadUInt32LittleEndian(format[8..])) * 8.0 / rate);

    /// <summary>Whether a file without any header is GSM 06.10: frames of 33 bytes, each beginning with 1101.</summary>
    public static bool IsGsm(byte[] file)
    {
        if (file.Length < 4 * 33) return false;
        for (int at = 0; at + 33 <= file.Length; at += 33)
            if (file[at] >> 4 != 0xD) return false;
        return true;
    }

    private static SoundTrack Aiff(byte[] file)
    {
        bool compressed = file[11] == (byte)'C';
        int channels = 0, bits = 0;
        long frames = 0;
        double rate = 0;
        string kind = "NONE";
        (int At, int Size)? data = null;
        bool common = false;
        long at = 12;
        while (at + 8 <= file.Length && (data == null || !common))
        {
            int body = (int)at + 8;
            long size = BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan((int)at + 4));
            if (Has(file, (int)at, "COMM"u8) && size >= 18 && body + size <= file.Length)
            {
                var f = file.AsSpan(body);
                (channels, frames, bits) = (BinaryPrimitives.ReadInt16BigEndian(f), BinaryPrimitives.ReadUInt32BigEndian(f[2..]), BinaryPrimitives.ReadInt16BigEndian(f[6..]));
                // an 80-bit float
                rate = Math.ScaleB(BinaryPrimitives.ReadUInt64BigEndian(f[10..]), (BinaryPrimitives.ReadUInt16BigEndian(f[8..]) & 0x7FFF) - 16383 - 63);
                if (compressed && size >= 22) kind = Encoding.ASCII.GetString(f.Slice(18, 4));
                common = true;
            }
            else if (Has(file, (int)at, "SSND"u8) && body + 8 <= file.Length)
            {
                if (size < 8 || size > file.Length - body) size = file.Length - body;
                long first = 8L + BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(body));   // behind the offset, the size of a block and as many bytes as the offset says
                if (first > size) first = size;
                data ??= (body + (int)first, (int)(size - first));
            }
            at = body + size + (size & 1);
        }
        if (!common) throw new InvalidDataException("AIFF without a COMM chunk.");
        int hertz = rate is >= 1 and < int.MaxValue ? (int)Math.Round(rate) : 0;
        if (kind == "ima4" && channels > 0 && hertz > 0)
            return new SoundTrack(SoundCodec.Adpcm, null, [data is { } d ? file.AsSpan(d.At, d.Size).ToArray() : []], hertz, channels) { Adpcm = new AdpcmLayout(AdpcmKind.ImaApple, 4, 34 * channels, []) };
        if (kind is "G722" or "GSM " or "gsm " or "G726" && channels > 0 && hertz > 0)
        {
            // G.726's bits a sample stand nowhere but in the size of the samples and their number
            byte[] stored = data is { } s ? file.AsSpan(s.At, s.Size).ToArray() : [];
            int each = frames > 0 && frames <= stored.Length * 4L && stored.Length * 8L / frames <= 5 ? (int)Math.Round(stored.Length * 8.0 / frames) : 4;
            var layout = new TelephoneLayout(kind == "G722" ? TelephoneKind.G722 : (kind == "G726" ? TelephoneKind.G726LowFirst : TelephoneKind.Gsm), Math.Clamp(each, 2, 5));
            if (!layout.IsValid(channels)) throw new NotSupportedException($"AIFF with {kind.Trim()} and {channels} channels: it has one.");
            return new SoundTrack(SoundCodec.Telephone, null, [stored], hertz, channels) { Telephone = layout };
        }
        int bytes = (bits + 7) / 8;
        PcmSampleFormat? pcm = kind switch
        {
            "NONE" or "none" or "twos" when bytes is >= 1 and <= 4 => new PcmSampleFormat { Bytes = bytes, SignedByte = 1, BigEndian = 1 },
            "sowt" when bytes is >= 1 and <= 4 => new PcmSampleFormat { Bytes = bytes, SignedByte = 1 },
            "raw " => new PcmSampleFormat { Bytes = 1 },
            "in24" or "in32" => new PcmSampleFormat { Bytes = kind == "in24" ? 3 : 4, BigEndian = 1 },
            "42ni" or "23ni" => new PcmSampleFormat { Bytes = kind == "42ni" ? 3 : 4 },
            "fl32" or "FL32" or "fl64" or "FL64" => new PcmSampleFormat { Bytes = kind[2] == '3' ? 4 : 8, IsFloat = 1, BigEndian = 1 },
            "alaw" or "ALAW" => new PcmSampleFormat { Bytes = 1, Law = 1 },
            "ulaw" or "ULAW" => new PcmSampleFormat { Bytes = 1, Law = 2 },
            _ => null,
        };
        if (pcm is not { } known) throw new NotSupportedException($"AIFF with compression '{kind}' and {bits} bits a sample: PCM, floating point, A-law, mu-law, IMA's ADPCM, G.722, G.726 and GSM load.");
        return Pcm(file, data ?? (file.Length, 0), known, hertz, channels);
    }

    private static SoundTrack Au(byte[] file)
    {
        if (file.Length < 24) throw new InvalidDataException("AU: a broken header.");
        uint Word(int k) => BinaryPrimitives.ReadUInt32BigEndian(file.AsSpan(4 * k));
        uint at = Word(1), size = Word(2), encoding = Word(3);
        if (at < 24 || at > file.Length) throw new InvalidDataException("AU: a broken header.");
        PcmSampleFormat? pcm = encoding switch
        {
            1 => new PcmSampleFormat { Bytes = 1, Law = 2 },
            >= 2 and <= 5 => new PcmSampleFormat { Bytes = (int)encoding - 1, SignedByte = 1, BigEndian = 1 },
            6 or 7 => new PcmSampleFormat { Bytes = encoding == 6 ? 4 : 8, IsFloat = 1, BigEndian = 1 },
            27 => new PcmSampleFormat { Bytes = 1, Law = 1 },
            _ => null,
        };
        if (size == 0 || size > file.Length - at) size = (uint)file.Length - at;
        TelephoneLayout? telephone = encoding switch
        {
            23 => new(TelephoneKind.G726LowFirst, 4),
            24 => new(TelephoneKind.G722),
            25 => new(TelephoneKind.G726LowFirst, 3),
            26 => new(TelephoneKind.G726LowFirst, 5),
            _ => null,
        };
        if (telephone != null)
        {
            if ((int)Word(4) <= 0) throw new InvalidDataException("AU: a broken header.");
            if (Word(5) != 1) throw new NotSupportedException($"AU with encoding {encoding} and {Word(5)} channels: it has one.");
            return new SoundTrack(SoundCodec.Telephone, null, [file.AsSpan((int)at, (int)size).ToArray()], (int)Word(4), 1) { Telephone = telephone };
        }
        if (pcm is not { } known) throw new NotSupportedException($"AU with encoding {encoding}: PCM, floating point, A-law, mu-law, G.722 and G.726 load.");
        return Pcm(file, ((int)at, (int)size), known, (int)Word(4), (int)Math.Min(Word(5), int.MaxValue));
    }

    private static SoundTrack Pcm(byte[] file, (int At, int Size) data, PcmSampleFormat format, int rate, int channels)
    {
        if (rate <= 0 || channels is <= 0 or > 65535) throw new InvalidDataException($"A sound of {channels} channels at {rate} Hz.");
        return new SoundTrack(SoundCodec.Pcm, null, [file.AsSpan(data.At, data.Size).ToArray()], rate, channels) { Pcm = format };
    }
}

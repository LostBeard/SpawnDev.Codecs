// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Apple's Core Audio Format: chunks with 64-bit sizes, big endian. "desc" says what the sound is, "data" has it behind a counter of edits, "pakt" has the sizes of the packets if they differ, and
// how many samples play, "kuki" what a codec needs besides.
//
// Written from Apple's Core Audio Format Specification 1.0 and from what ffmpeg 8.1 writes and plays (measured as a black box, 2026-12-23). ffmpeg's FLAC in CAF comes without a "kuki"; then the
// first frame's header has what STREAMINFO would say.

using System.Buffers.Binary;
using System.Text;
using SpawnDev.Codecs.Audio.Adpcm;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Container;

/// <summary>Reads CAF files.</summary>
internal static class CafReader
{
    /// <summary>The file's track, one of the two; null for another kind of file.</summary>
    public static (SoundTrack? Sound, UndecodedAudio? Undecoded)? Read(byte[] file)
    {
        if (!file.AsSpan().StartsWith("caff"u8)) return null;
        ReadOnlyMemory<byte> description = default, cookie = default, table = default;
        (int At, int Size)? data = null;
        long at = 8;
        while (at + 12 <= file.Length)
        {
            var id = file.AsSpan((int)at, 4);
            int body = (int)at + 12;
            long size = BinaryPrimitives.ReadInt64BigEndian(file.AsSpan((int)at + 4));
            if (size < 0 || size > file.Length - body) size = file.Length - body;   // -1: up to the end of the file
            var chunk = file.AsMemory(body, (int)size);
            if (id.SequenceEqual("desc"u8)) description = chunk;
            else if (id.SequenceEqual("kuki"u8)) cookie = chunk;
            else if (id.SequenceEqual("pakt"u8)) table = chunk;
            else if (id.SequenceEqual("data"u8) && size >= 4) data ??= (body + 4, (int)size - 4);
            at = body + size;
        }
        if (description.Length < 32) throw new InvalidDataException("CAF without its description.");
        var (first, length) = data ?? throw new InvalidDataException("CAF without samples.");
        var d = description.Span;
        uint Word(int k) => BinaryPrimitives.ReadUInt32BigEndian(description.Span[k..]);
        double exact = BinaryPrimitives.ReadDoubleBigEndian(d);
        int rate = exact is >= 1 and < int.MaxValue ? (int)Math.Round(exact) : 0;
        string kind = Encoding.Latin1.GetString(d.Slice(8, 4));
        uint flags = Word(12), packetBytes = Word(16), packetSamples = Word(20), channels = Word(24), bits = Word(28);
        if (rate == 0 || channels is 0 or > 65535) throw new InvalidDataException($"CAF: a sound of {channels} channels at {exact} Hz.");
        int count = (int)channels;
        byte[] All() => file.AsSpan(first, length).ToArray();

        // how many samples play, and those of the encoder before and behind them
        long play = -1, start = 0;
        if (table.Length >= 24)
        {
            play = BinaryPrimitives.ReadInt64BigEndian(table.Span[8..]);
            start = Math.Max(0, BinaryPrimitives.ReadInt32BigEndian(table.Span[16..]));
            if (play <= 0) play = -1;
        }

        PcmSampleFormat? pcm = kind switch
        {
            "lpcm" when (flags & 1) != 0 && bits is 32 or 64 => new PcmSampleFormat { Bytes = (int)bits / 8, IsFloat = 1 },
            "lpcm" when (flags & 1) == 0 && bits is >= 1 and <= 32 => new PcmSampleFormat { Bytes = (int)(bits + 7) / 8, SignedByte = 1 },
            "alaw" => new PcmSampleFormat { Bytes = 1, Law = 1 },
            "ulaw" => new PcmSampleFormat { Bytes = 1, Law = 2 },
            _ => null,
        };
        if (pcm is { } known)
        {
            if (packetBytes != known.Bytes * channels || packetSamples != 1) throw new NotSupportedException($"CAF with {bits} bits a sample in {packetBytes} bytes for {channels} channels.");
            known.BigEndian = (flags & 2) != 0 ? 0 : 1;
            return (new SoundTrack(SoundCodec.Pcm, null, [All()], rate, count) { Pcm = known }, null);
        }
        if (kind == "ima4")
        {
            var layout = new AdpcmLayout(AdpcmKind.ImaApple, 4, 34 * count, []);
            return (new SoundTrack(SoundCodec.Adpcm, null, [All()], rate, count) { Adpcm = layout, Start = start, Length = play }, null);
        }
        if (kind == "agsm" || kind == "ms\0\x31")
        {
            var layout = new TelephoneLayout(kind == "agsm" ? TelephoneKind.Gsm : TelephoneKind.GsmMicrosoft);
            if (!layout.IsValid(count)) throw new NotSupportedException($"CAF with GSM and {channels} channels: it has one.");
            return (new SoundTrack(SoundCodec.Telephone, null, [All()], rate, count) { Telephone = layout, Start = start, Length = play }, null);
        }
        if (kind is "ms\0\x02" or "ms\0\x11")   // WAV's formats by their numbers; Microsoft's with its usual coefficients
        {
            var layout = new AdpcmLayout(kind[3] == 2 ? AdpcmKind.Microsoft : AdpcmKind.Ima, bits == 3 ? 3 : 4, (int)Math.Min(packetBytes, int.MaxValue), kind[3] == 2 ? AdpcmEncoderGpu.Coefficients : []);
            if (!layout.IsValid(count)) throw new InvalidDataException($"CAF: ADPCM in packets of {packetBytes} bytes for {channels} channels.");
            return (new SoundTrack(SoundCodec.Adpcm, null, [All()], rate, count) { Adpcm = layout, Start = start, Length = play }, null);
        }
        if (kind is ".mp3" or "mp3 " or ".mp2" or ".mp1") return (new SoundTrack(SoundCodec.Mp3, null, [All()], rate, count) { Start = start, Length = play }, null);

        var packets = Packets(file.AsMemory(first, length), table, packetBytes, packetSamples);
        if (kind == "flac" && packets.Count > 0)
            return (new SoundTrack(SoundCodec.Flac, StreamInfo(cookie.Span, packets[0].Data, rate, count), packets.Select(p => p.Data).ToList(), rate, count) { Start = start, Length = play }, null);
        if (kind == "opus" && channels <= 2)
        {
            // samples a second of the packets' table: what the description says; Opus counts 48000
            byte[] head = [.. "OpusHead"u8, 1, (byte)channels, 0, 0, 0, 0, 0, 0, 0, 0, 0];
            BinaryPrimitives.WriteUInt16LittleEndian(head.AsSpan(10), (ushort)Math.Min(start * 48000 / rate, ushort.MaxValue));
            return (new SoundTrack(SoundCodec.Opus, head, packets.Select(p => p.Data).ToList(), 48000, count) { Length = play < 0 ? -1 : play * 48000 / rate }, null);
        }
        var undecoded = new List<UndecodedAudioPacket>();
        long time = -start;
        foreach (var (bytes, samples) in packets)
        {
            undecoded.Add(new UndecodedAudioPacket(bytes, time, samples));
            time += samples;
        }
        // AAC's has the descriptors of an esds box, without its version and flags
        byte[]? config = cookie.IsEmpty ? null : kind == "aac " ? VideoLoaderGpu.DecoderConfig([0, 0, 0, 0, .. cookie.Span]).Config ?? cookie.ToArray() : cookie.ToArray();
        return (null, new UndecodedAudio(kind.TrimEnd(), config, rate, count, rate, start, undecoded));
    }

    /// <summary>The packets with their samples: all of one size, or as the table says (numbers of 7 bits a byte, the most significant first; the highest bit: more follow).</summary>
    private static List<(byte[] Data, long Samples)> Packets(ReadOnlyMemory<byte> data, ReadOnlyMemory<byte> table, uint bytes, uint samples)
    {
        var packets = new List<(byte[], long)>();
        if (bytes != 0 && samples != 0)
        {
            for (long at = 0; at + bytes <= data.Length; at += bytes) packets.Add((data.Slice((int)at, (int)bytes).ToArray(), samples));
            return packets;
        }
        if (table.Length < 24) throw new InvalidDataException("CAF: packets of different sizes without their table.");
        int entry = 24;
        long Number()
        {
            var t = table.Span;
            long value = 0;
            bool more = true;
            while (more && entry < t.Length && value < 1L << 40)
            {
                more = (t[entry] & 0x80) != 0;
                value = value << 7 | (uint)(t[entry++] & 0x7F);
            }
            return value;
        }
        long first = 0;
        for (long left = BinaryPrimitives.ReadInt64BigEndian(table.Span); left > 0 && entry < table.Length; left--)
        {
            long size = bytes != 0 ? bytes : Number(), length = samples != 0 ? samples : Number();
            if (size > data.Length - first) break;   // the file is cut off
            packets.Add((data.Slice((int)first, (int)size).ToArray(), length));
            first += size;
        }
        return packets;
    }

    /// <summary>FLAC's STREAMINFO: from the cookie, where it stands behind its block header (behind "dfLa" with version and flags, or "fLaC"), or made of the first frame's header.</summary>
    private static byte[] StreamInfo(ReadOnlySpan<byte> cookie, byte[] frame, int rate, int channels)
    {
        for (int at = 0; at + 38 <= cookie.Length; at++)
            if ((cookie[at] & 0x7F) == 0 && cookie[at + 1] == 0 && cookie[at + 2] == 0 && cookie[at + 3] == 34 && (at == 0 || at >= 4)
                && (cookie[at + 14] << 12 | cookie[at + 15] << 4 | cookie[at + 16] >> 4) == rate)   // 20 bits behind the sizes of blocks and frames
                return cookie.Slice(at + 4, 34).ToArray();
        int bits = frame.Length < 4 ? 0 : (frame[3] >> 1 & 7) switch { 1 => 8, 2 => 12, 4 => 16, 5 => 20, 6 => 24, 7 => 32, _ => 0 };
        if (bits == 0 || channels > 8) throw new InvalidDataException("CAF: FLAC without its STREAMINFO.");
        var info = new byte[34];
        (info[1], info[2], info[3]) = (16, 0xFF, 0xFF);   // blocks of 16 to 65535 samples; the sizes of the frames, the length and the MD5: unknown
        info[10] = (byte)(rate >> 12);
        info[11] = (byte)(rate >> 4);
        info[12] = (byte)(rate << 4 | channels - 1 << 1 | bits - 1 >> 4);
        info[13] = (byte)(bits - 1 << 4);
        return info;
    }
}

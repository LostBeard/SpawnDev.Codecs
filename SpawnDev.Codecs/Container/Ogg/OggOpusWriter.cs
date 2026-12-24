// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Ogg Opus writer: frames already-encoded Opus packets into an Ogg logical bitstream (RFC 3533 pages and lacing, RFC 7845
// OpusHead / OpusTags headers and granule positions, RFC 6716 packets). It runs on the host because it only frames bytes
// that are already encoded into the caller's Stream (the same role as IvfWriter); it never reads or changes a sample.
//
// The pages are laid out as in the files that FFmpeg 8.1's ogg muxer writes (OggPager; see Plans/PLAN-CleanRoom-Rewrite.md, Component A):
//   * OpusHead alone on the first page, OpusTags on the page(s) after it.
//   * The first audio page starts PreSkip samples before the first packet's pts.
//   * A page's granule position is pts + duration + PreSkip of the last packet that ends on it (RFC 7845 section 4).
//   * Finish() writes the open page with the end-of-stream flag; a stream with no audio packets ends after OpusTags.

using System.Buffers.Binary;
using System.Text;

namespace SpawnDev.Codecs.Container.Ogg;

/// <summary>Settings of an <see cref="OggOpusWriter"/> (the OpusHead and OpusTags fields and the page layout).</summary>
public sealed record OggOpusWriterOptions
{
    /// <summary>Output channels: 1 or 2 (channel mapping family 0), or as many as <see cref="OpusHead"/> says.</summary>
    public required int Channels { get; init; }

    /// <summary>Samples at 48 kHz the decoder drops from the start (the encoder's lookahead, RFC 7845 section 4.2).</summary>
    public required int PreSkip { get; init; }

    /// <summary>
    /// The whole OpusHead packet, for the channel mapping families that need more than the settings here say (surround sound, ambisonics, separate channels:
    /// <see cref="SpawnDev.Codecs.Audio.Opus.OpusMultistreamEncoderGpu.GetOpusHead"/>). <see cref="Channels"/> and <see cref="PreSkip"/> must be those in it, and
    /// <see cref="InputSampleRate"/> and <see cref="OutputGain"/> are not used. Null: an OpusHead of family 0.
    /// </summary>
    public byte[]? OpusHead { get; init; }

    /// <summary>The original input sample rate, informational (OpusHead).</summary>
    public int InputSampleRate { get; init; } = 48000;

    /// <summary>Output gain in Q7.8 dB (OpusHead).</summary>
    public short OutputGain { get; init; }

    /// <summary>The OpusTags vendor string.</summary>
    public string Vendor { get; init; } = "ffmpeg";

    /// <summary>User comments, written in order as "KEY=value"; null for none.</summary>
    public IReadOnlyList<KeyValuePair<string, string>>? Tags { get; init; }

    /// <summary>The logical bitstream serial number.</summary>
    public uint Serial { get; init; }

    /// <summary>Preferred page duration in microseconds (0 = no duration limit, pages close only when full).</summary>
    public long PageDurationUs { get; init; } = 1_000_000;
}

/// <summary>
/// Writes an Ogg Opus file (RFC 7845) to a <see cref="Stream"/> from already-encoded Opus packets. The header pages are
/// written by the constructor; call <see cref="WritePacket"/> per audio packet, then <see cref="Finish"/> (or dispose).
/// </summary>
public sealed class OggOpusWriter : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly int _preSkip;
    private readonly OggPager _pages;
    private bool _finished, _disposed;

    /// <summary>Start an Ogg Opus stream on <paramref name="stream"/> and write its OpusHead and OpusTags pages.</summary>
    public OggOpusWriter(Stream stream, OggOpusWriterOptions options, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(options);
        if (!stream.CanWrite) throw new ArgumentException("The stream is not writable.", nameof(stream));
        if (options.OpusHead is { } head)
        {
            if (head.Length < 19 || !head.AsSpan(0, 8).SequenceEqual("OpusHead"u8)) throw new ArgumentException("Not an OpusHead.", nameof(options));
            if (head[9] != options.Channels || BinaryPrimitives.ReadUInt16LittleEndian(head.AsSpan(10)) != options.PreSkip)
                throw new ArgumentException("Channels and PreSkip are not those of the OpusHead.", nameof(options));
        }
        else if (options.Channels is not (1 or 2)) throw new ArgumentOutOfRangeException(nameof(options), "Channels must be 1 or 2 without an OpusHead.");
        if (options.PreSkip is < 0 or > ushort.MaxValue) throw new ArgumentOutOfRangeException(nameof(options), "PreSkip must be 0..65535.");
        if (options.InputSampleRate < 0) throw new ArgumentOutOfRangeException(nameof(options), "InputSampleRate must not be negative.");
        if (options.PageDurationUs < 0) throw new ArgumentOutOfRangeException(nameof(options), "PageDurationUs must not be negative.");
        ArgumentNullException.ThrowIfNull(options.Vendor);
        _stream = stream;
        _leaveOpen = leaveOpen;
        _preSkip = options.PreSkip;
        _pages = new OggPager(stream, options.Serial, 48000, options.PageDurationUs);
        _pages.WriteHeaders(options.OpusHead ?? BuildOpusHead(options));
        _pages.WriteHeaders(BuildOpusTags(options));
    }

    /// <summary>The OpusHead packet (RFC 7845 section 5.1), channel mapping family 0.</summary>
    internal static byte[] BuildOpusHead(OggOpusWriterOptions o)
    {
        var head = new byte[19];
        "OpusHead"u8.CopyTo(head);
        head[8] = 1;                                                            // version
        head[9] = (byte)o.Channels;
        BinaryPrimitives.WriteUInt16LittleEndian(head.AsSpan(10), (ushort)o.PreSkip);
        BinaryPrimitives.WriteUInt32LittleEndian(head.AsSpan(12), (uint)o.InputSampleRate);
        BinaryPrimitives.WriteInt16LittleEndian(head.AsSpan(16), o.OutputGain);
        head[18] = 0;                                                           // mapping family 0
        return head;
    }

    /// <summary>The OpusTags packet (RFC 7845 section 5.2): vendor, then each comment as "KEY=value".</summary>
    internal static byte[] BuildOpusTags(OggOpusWriterOptions o)
    {
        var vendor = Encoding.UTF8.GetBytes(o.Vendor);
        var tags = o.Tags ?? Array.Empty<KeyValuePair<string, string>>();
        var fields = new byte[tags.Count][];
        long length = 8 + 4 + vendor.Length + 4;
        for (int i = 0; i < tags.Count; i++)
        {
            fields[i] = Encoding.UTF8.GetBytes(tags[i].Key + "=" + tags[i].Value);
            length += 4 + fields[i].Length;
        }
        if (length > int.MaxValue) throw new ArgumentException("OpusTags is too large.");
        var t = new byte[length];
        "OpusTags"u8.CopyTo(t);
        int p = 8;
        BinaryPrimitives.WriteUInt32LittleEndian(t.AsSpan(p), (uint)vendor.Length); p += 4;
        vendor.CopyTo(t, p); p += vendor.Length;
        BinaryPrimitives.WriteUInt32LittleEndian(t.AsSpan(p), (uint)fields.Length); p += 4;
        foreach (var f in fields)
        {
            BinaryPrimitives.WriteUInt32LittleEndian(t.AsSpan(p), (uint)f.Length); p += 4;
            f.CopyTo(t, p); p += f.Length;
        }
        return t;
    }

    /// <summary>
    /// Add one audio packet. <paramref name="pts"/> is its first sample in 48 kHz samples (the first packet at -PreSkip);
    /// <paramref name="duration"/> is how many 48 kHz samples it covers (the last packet: up to the stream's end).
    /// </summary>
    public void WritePacket(ReadOnlySpan<byte> packet, long pts, int duration)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) throw new InvalidOperationException("The stream is finished.");
        if (duration < 0) throw new ArgumentOutOfRangeException(nameof(duration));
        _pages.Write(packet, pts + duration + _preSkip, pts, _preSkip);
    }

    /// <summary>Write the last page (end-of-stream flag) and flush the stream. Further packets are refused.</summary>
    public void Finish()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) return;
        _finished = true;
        _pages.Finish();
    }

    /// <summary>Finish the stream (if not finished) and close it unless leaveOpen was set.</summary>
    public void Dispose()
    {
        if (_disposed) return;
        try { Finish(); }
        finally
        {
            _disposed = true;
            if (!_leaveOpen) _stream.Dispose();
        }
    }
}

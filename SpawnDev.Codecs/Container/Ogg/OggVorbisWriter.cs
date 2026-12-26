// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Ogg Vorbis writer: frames already-encoded Vorbis packets into an Ogg logical bitstream (Vorbis I specification, appendix A). It runs on the host because it only frames bytes that are already
// encoded. The pages are FFmpeg's (OggPager).

namespace SpawnDev.Codecs.Container.Ogg;

/// <summary>
/// Writes an Ogg Vorbis file to a <see cref="Stream"/> from already-encoded packets. The constructor writes the three header packets; call <see cref="WritePacket"/> for each packet of sound, then
/// <see cref="Finish"/> (or dispose).
/// </summary>
public sealed class OggVorbisWriter : IDisposable
{
    private readonly Stream _stream;
    private readonly bool _leaveOpen;
    private readonly OggPager _pages;
    private long _position;
    private bool _finished, _disposed;

    /// <summary>Starts an Ogg Vorbis stream on <paramref name="stream"/> and writes its headers.</summary>
    /// <param name="stream">Where the file goes.</param>
    /// <param name="identification">The first header packet, such as <see cref="SpawnDev.Codecs.Audio.Vorbis.VorbisEncoderGpu.IdentificationHeader"/>.</param>
    /// <param name="comment">The second one.</param>
    /// <param name="setup">The third one.</param>
    /// <param name="serial">The logical bitstream serial number.</param>
    /// <param name="pageDurationUs">The sound in a page in microseconds; 0: as much as fits.</param>
    /// <param name="leaveOpen">Whether the stream stays open after this is disposed.</param>
    public OggVorbisWriter(Stream stream, byte[] identification, byte[] comment, byte[] setup, uint serial = 0, long pageDurationUs = 1_000_000, bool leaveOpen = false)
    {
        ArgumentNullException.ThrowIfNull(stream);
        ArgumentNullException.ThrowIfNull(comment);
        ArgumentNullException.ThrowIfNull(setup);
        if (!stream.CanWrite) throw new ArgumentException("The stream is not writable.", nameof(stream));
        if (identification is not { Length: >= 30 } || identification[0] != 1 || !identification.AsSpan(1, 6).SequenceEqual("vorbis"u8))
            throw new ArgumentException("Not a Vorbis identification header.", nameof(identification));
        ArgumentOutOfRangeException.ThrowIfNegative(pageDurationUs);
        int rate = System.Buffers.Binary.BinaryPrimitives.ReadInt32LittleEndian(identification.AsSpan(12));
        if (rate <= 0) throw new ArgumentException("The identification header has no sample rate.", nameof(identification));
        _stream = stream;
        _leaveOpen = leaveOpen;
        _pages = new OggPager(stream, serial, rate, pageDurationUs);
        _pages.WriteHeaders(identification);
        _pages.WriteHeaders(comment, setup);
    }

    /// <summary>Adds a packet of sound. <paramref name="granulePosition"/> is where the sound ends after it, in samples of one channel.</summary>
    public void WritePacket(ReadOnlySpan<byte> packet, long granulePosition)
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) throw new InvalidOperationException("The stream is finished.");
        _pages.Write(packet, granulePosition, _position);
        _position = granulePosition;
    }

    /// <summary>Writes the last page (end-of-stream flag) and flushes the stream. Further packets are refused.</summary>
    public void Finish()
    {
        ObjectDisposedException.ThrowIf(_disposed, this);
        if (_finished) return;
        _finished = true;
        _pages.Finish();
    }

    /// <summary>Finishes the stream (if it is not finished) and closes it unless leaveOpen was set.</summary>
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

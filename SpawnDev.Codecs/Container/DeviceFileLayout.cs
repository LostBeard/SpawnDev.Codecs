// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// A container file laid out on the host while its media payloads stay on the accelerator. The muxers (Mp4Writer,
// WebMWriter) write their framing (box and element headers, sample tables, cues) to this stream as they would to any
// seekable stream; a payload that lives in an accelerator buffer is written as a reference instead
// (IExternalPayloadSink.WriteExternal: its offset in that buffer and its length), which moves the file on by the
// payload's length without any bytes. What is left is the framing bytes plus the file as a list of segments in file
// order (framing or payload); DeviceFileAssembler gathers the two into the file on the accelerator, so the media never
// passes through the host or the .NET heap.
// Back-patches (the MP4 mdat size, the WebM segment size, SeekHead, duration) land in framing bytes; a write over a
// payload reference is a muxer bug and throws.

namespace SpawnDev.Codecs.Container;

/// <summary>A muxer output that can take a payload held elsewhere (an accelerator buffer) by reference.</summary>
internal interface IExternalPayloadSink
{
    /// <summary>
    /// Append <paramref name="length"/> bytes of payload that live at <paramref name="source"/> in the payload store,
    /// at the end of the file.
    /// </summary>
    void WriteExternal(long source, int length);
}

/// <summary>The framing of a file on the host, its payloads by reference (see the file header).</summary>
internal sealed class DeviceFileLayout : Stream, IExternalPayloadSink
{
    /// <summary>
    /// A run of the file: <see cref="Length"/> bytes at <see cref="FileStart"/>, taken from <see cref="Source"/> in the
    /// framing bytes, or (<see cref="External"/>) in the payload store.
    /// </summary>
    public readonly record struct Segment(long FileStart, long Length, bool External, long Source);

    private readonly MemoryStream _framing = new();
    private readonly List<Segment> _segments = new();
    private long _length, _position;

    /// <summary>The file in order: framing and payload references.</summary>
    public IReadOnlyList<Segment> Segments => _segments;

    /// <summary>Every framing byte, in the order written (a segment's <see cref="Segment.Source"/> indexes it).</summary>
    public ReadOnlySpan<byte> Framing => _framing.GetBuffer().AsSpan(0, (int)_framing.Length);

    /// <inheritdoc/>
    public override bool CanRead => false;
    /// <inheritdoc/>
    public override bool CanSeek => true;
    /// <inheritdoc/>
    public override bool CanWrite => true;
    /// <inheritdoc/>
    public override long Length => _length;

    /// <inheritdoc/>
    public override long Position
    {
        get => _position;
        set
        {
            if (value < 0 || value > _length) throw new ArgumentOutOfRangeException(nameof(value), "A position inside the file or at its end.");
            _position = value;
        }
    }

    /// <inheritdoc/>
    public override long Seek(long offset, SeekOrigin origin)
    {
        Position = origin switch
        {
            SeekOrigin.Begin => offset,
            SeekOrigin.Current => _position + offset,
            SeekOrigin.End => _length + offset,
            _ => throw new ArgumentOutOfRangeException(nameof(origin)),
        };
        return _position;
    }

    /// <inheritdoc/>
    public override void Write(byte[] buffer, int offset, int count) => Write(buffer.AsSpan(offset, count));

    /// <inheritdoc/>
    public override void WriteByte(byte value) => Write([value]);

    /// <inheritdoc/>
    public override void Write(ReadOnlySpan<byte> bytes)
    {
        // over bytes already in the file (a back-patch): framing only
        while (bytes.Length > 0 && _position < _length)
        {
            var seg = _segments[Find(_position)];
            if (seg.External) throw new InvalidOperationException($"A write at {_position} over a media payload held by reference.");
            long within = _position - seg.FileStart;
            int n = (int)Math.Min(bytes.Length, seg.Length - within);
            bytes[..n].CopyTo(_framing.GetBuffer().AsSpan((int)(seg.Source + within), n));
            bytes = bytes[n..];
            _position += n;
        }
        if (bytes.Length == 0) return;
        // at the end: new framing
        long source = _framing.Length;
        _framing.Position = source;
        _framing.Write(bytes);
        if (_segments.Count > 0 && _segments[^1] is { External: false } last && last.Source + last.Length == source)
            _segments[^1] = last with { Length = last.Length + bytes.Length };
        else
            _segments.Add(new Segment(_length, bytes.Length, false, source));
        _length += bytes.Length;
        _position = _length;
    }

    /// <inheritdoc/>
    public void WriteExternal(long source, int length)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(source);
        ArgumentOutOfRangeException.ThrowIfNegative(length);
        if (_position != _length) throw new InvalidOperationException("A payload held by reference is appended at the end of the file.");
        if (length == 0) return;
        _segments.Add(new Segment(_length, length, true, source));
        _length += length;
        _position = _length;
    }

    /// <summary>The segment holding file offset <paramref name="position"/> (inside the file).</summary>
    private int Find(long position)
    {
        int lo = 0, hi = _segments.Count - 1;
        while (lo < hi)
        {
            int mid = (lo + hi + 1) >> 1;
            if (_segments[mid].FileStart <= position) lo = mid; else hi = mid - 1;
        }
        return lo;
    }

    /// <inheritdoc/>
    public override void Flush() { }
    /// <inheritdoc/>
    public override int Read(byte[] buffer, int offset, int count) => throw new NotSupportedException();
    /// <inheritdoc/>
    public override void SetLength(long value) => throw new NotSupportedException();
}

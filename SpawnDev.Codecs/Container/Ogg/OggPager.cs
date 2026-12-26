// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Packets -> the pages of one Ogg logical bitstream (RFC 3533), laid out as FFmpeg 8.1's ogg muxer does, worked out by running the ffmpeg binary and reading its output pages:
//   * The first header packet is alone on the first page (beginning-of-stream flag), the others are on the page(s) after it, all with granule 0. A page on which no packet ends has granule -1.
//   * Before a packet of sound is added, the open page is written out when its body and the packet exceed 65025 bytes (255 segments of 255), or when the packet starts at least the page duration
//     after the page's start, in microseconds rounded to nearest (halves up). A page starts where the first packet with data on it starts, a continued packet included.
//   * A packet that does not fit in the open page's 255 lacing values continues on the next page (continued-packet flag).
//   * The last page has the end-of-stream flag. CRC-32 per RFC 3533 (polynomial 0x04C11DB7, no reflection, initial value 0).

using System.Buffers.Binary;

namespace SpawnDev.Codecs.Container.Ogg;

/// <summary>Lays packets out in Ogg pages (see the file header). It frames bytes on the host, for <see cref="OggOpusWriter"/>, <see cref="OggVorbisWriter"/> and FLAC
/// (<see cref="SpawnDev.Codecs.Audio.Flac.FlacEncoderGpu.EncodeOggAsync"/>).</summary>
internal sealed class OggPager
{
    private const int MaxSegments = 255;
    private const int MaxBody = 255 * 255;

    private readonly Stream _stream;
    private readonly uint _serial;
    private readonly int _rate;
    private readonly long _pageDurationUs;

    // The open page.
    private readonly byte[] _page = new byte[27 + MaxSegments + MaxBody];
    private readonly byte[] _segments = new byte[MaxSegments];
    private int _segmentCount, _bodyLength;
    private bool _pageOpen, _pageContinued;
    private long _pageGranule = -1, _pageStart;

    private uint _sequence;
    private bool _bos = true, _audioStarted;

    /// <param name="stream">Where the pages go.</param>
    /// <param name="serial">The logical bitstream serial number.</param>
    /// <param name="rate">How many units of a packet's start are a second.</param>
    /// <param name="pageDurationUs">The sound in a page in microseconds; 0: as much as fits.</param>
    public OggPager(Stream stream, uint serial, int rate, long pageDurationUs) => (_stream, _serial, _rate, _pageDurationUs) = (stream, serial, rate, pageDurationUs);

    /// <summary>Header packets on their own page(s), written out at once.</summary>
    public void WriteHeaders(params byte[][] packets) => WriteHeaders(last: false, packets);

    /// <summary>As the other one; <paramref name="last"/>: no packet of sound follows, the stream ends with this page.</summary>
    public void WriteHeaders(bool last, params byte[][] packets)
    {
        OpenPage(continued: false, start: 0);
        foreach (var packet in packets) AppendPacket(packet, granule: 0, start: 0);
        WritePage(eos: last);
    }

    /// <summary>A packet of sound that starts at <paramref name="start"/>; <paramref name="granule"/> is the position after it. The first page begins <paramref name="lead"/> before its first packet.</summary>
    public void Write(ReadOnlySpan<byte> packet, long granule, long start, long lead = 0)
    {
        if (!_audioStarted)
        {
            _audioStarted = true;
            OpenPage(continued: false, start - lead);
        }
        else if (_pageOpen && _segmentCount > 0 && (_bodyLength + (long)packet.Length > MaxBody || PageDurationReached(start)))
            WritePage(eos: false);
        if (!_pageOpen) OpenPage(continued: false, start);
        AppendPacket(packet, granule, start);
    }

    /// <summary>Writes the open page as the last one.</summary>
    public void Finish()
    {
        if (_pageOpen) WritePage(eos: true);
        _stream.Flush();
    }

    private bool PageDurationReached(long start)
    {
        if (_pageDurationUs <= 0) return false;
        // in microseconds, rounded to nearest with halves away from zero
        Int128 num = (Int128)(start - _pageStart) * 1_000_000;
        int half = _rate / 2;
        Int128 us = num >= 0 ? (num + half) / _rate : -((-num + half) / _rate);
        return us >= _pageDurationUs;
    }

    private void OpenPage(bool continued, long start)
    {
        _pageOpen = true;
        _pageContinued = continued;
        _pageStart = start;
        _pageGranule = -1;
        _segmentCount = 0;
        _bodyLength = 0;
    }

    // Lace one packet into the open page, continuing on new pages while it does not fit.
    private void AppendPacket(ReadOnlySpan<byte> packet, long granule, long start)
    {
        int at = 0;
        while (true)
        {
            if (_segmentCount == MaxSegments)
            {
                // The page is full: write it out. The next page continues this packet unless none of it is laced yet.
                WritePage(eos: false);
                OpenPage(continued: at > 0, start);
            }
            int lace = Math.Min(255, packet.Length - at);
            packet.Slice(at, lace).CopyTo(_page.AsSpan(27 + MaxSegments + _bodyLength));
            _segments[_segmentCount++] = (byte)lace;
            _bodyLength += lace;
            at += lace;
            if (lace < 255)
            {
                _pageGranule = granule;                                         // the packet ends on this page
                return;
            }
        }
    }

    // Write the open page: header, lacing values, body, CRC.
    private void WritePage(bool eos)
    {
        int headerLength = 27 + _segmentCount;
        var page = _page.AsSpan();
        // The body was laced in after a full-size segment table; move it up behind the actual one.
        if (_segmentCount < MaxSegments)
            page.Slice(27 + MaxSegments, _bodyLength).CopyTo(page.Slice(headerLength));
        "OggS"u8.CopyTo(page);
        page[4] = 0;                                                            // stream structure version
        page[5] = (byte)((_pageContinued ? 1 : 0) | (_bos ? 2 : 0) | (eos ? 4 : 0));
        BinaryPrimitives.WriteInt64LittleEndian(page.Slice(6), _pageGranule);
        BinaryPrimitives.WriteUInt32LittleEndian(page.Slice(14), _serial);
        BinaryPrimitives.WriteUInt32LittleEndian(page.Slice(18), _sequence);
        BinaryPrimitives.WriteUInt32LittleEndian(page.Slice(22), 0);
        page[26] = (byte)_segmentCount;
        _segments.AsSpan(0, _segmentCount).CopyTo(page.Slice(27));
        var bytes = page.Slice(0, headerLength + _bodyLength);
        BinaryPrimitives.WriteUInt32LittleEndian(page.Slice(22), OggCrc32.Compute(bytes));
        _stream.Write(bytes);
        _sequence++;
        _bos = false;
        _pageOpen = false;
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions (AV1 specification,
// libaom: BSD-2-Clause + AV1 Patent License 1.0).
//
// AV1 OBU layer (spec 5.3 - 5.12, 7.5): walks the OBUs of one temporal unit, keeps the sequence header, reads frame headers
// against the reference state (Av1FrameHeaderReader), and gathers each frame's tiles from its tile groups (tile_start_and_end,
// tile_size_minus_1 in TileSizeBytes little-endian bytes, the last tile taking the rest). Operating point 0 is decoded, as
// libaom does by default (AVIF files may name another): OBUs of layers outside its operating_point_idc are dropped. Metadata, padding and tile-list OBUs are
// skipped. Host side: the OBU and header bits are metadata; the tile bytes are located, not read.

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>One tile of a frame: its index (raster order) and where its bytes are in the temporal unit.</summary>
public readonly record struct Av1TileData(int TileNum, int Offset, int Length);

/// <summary>A frame ready to decode (header + every tile), or a shown existing frame (header only).</summary>
public sealed class Av1ParsedFrame
{
    /// <summary>The frame header.</summary>
    public required Av1FrameHeader Header { get; init; }
    /// <summary>The tiles in tile order (empty for show_existing_frame).</summary>
    public List<Av1TileData> Tiles { get; } = new();
}

/// <summary>Reads AV1 temporal units into frames.</summary>
public sealed class Av1ObuParser
{
    /// <summary>OBU types.</summary>
    public const int ObuSequenceHeader = 1, ObuTemporalDelimiter = 2, ObuFrameHeader = 3, ObuTileGroup = 4, ObuMetadata = 5,
        ObuFrame = 6, ObuRedundantFrameHeader = 7, ObuTileList = 8, ObuPadding = 15;

    private Av1FrameHeader? _pending;          // a frame whose tile groups are still arriving
    private Av1ParsedFrame? _pendingFrame;

    /// <summary>The active sequence header (null before the first).</summary>
    public Av1SequenceHeader? Sequence { get; private set; }
    /// <summary>The reference state the frame headers read; the decoder updates it after each frame.</summary>
    public Av1ReferenceState References { get; } = new();
    /// <summary>The operating point decoded (0, like libaom's default).</summary>
    public int OperatingPoint { get; set; }
    /// <summary>The highest spatial layer decoded; larger ones are dropped (AVIF's layer selector). Default 3, all of them.</summary>
    internal int MaxSpatialLayer { get; set; } = 3;

    /// <summary>
    /// Parse one temporal unit. Each frame is returned once all its tiles are in (or at once for show_existing_frame). The
    /// caller decodes it and then calls <see cref="Av1FrameHeaderReader.UpdateReferences"/> before the next frame's header is
    /// read, so this enumerates lazily: read a frame, decode it, update the references, continue.
    /// </summary>
    public IEnumerable<Av1ParsedFrame> ParseTemporalUnit(ReadOnlyMemory<byte> tu)
    {
        int pos = 0;
        while (pos < tu.Length)
        {
            var (type, temporalId, spatialId, hasExt, payloadStart, payloadLength) = ReadObuHeader(tu.Span, pos);
            pos = payloadStart + payloadLength;
            if (type != ObuSequenceHeader && type != ObuTemporalDelimiter && hasExt && Sequence != null)
            {
                if (spatialId > MaxSpatialLayer) continue;
                int idc = Sequence.OperatingPointIdc[Math.Min(OperatingPoint, Sequence.OperatingPointIdc.Length - 1)];
                if (idc != 0)
                {
                    bool inTemporal = ((idc >> temporalId) & 1) != 0;
                    bool inSpatial = ((idc >> (spatialId + 8)) & 1) != 0;
                    if (!inTemporal || !inSpatial) continue;
                }
            }
            var payload = tu.Slice(payloadStart, payloadLength);
            switch (type)
            {
                case ObuSequenceHeader:
                    Sequence = Av1SequenceHeaderParser.Parse(payload.Span);
                    break;
                case ObuTemporalDelimiter:
                    _pending = null;
                    _pendingFrame = null;
                    break;
                case ObuFrameHeader:
                case ObuRedundantFrameHeader:
                case ObuFrame:
                {
                    if (Sequence == null) throw new InvalidDataException("AV1: frame header before any sequence header.");
                    if (_pending != null && type != ObuFrame) break;   // a copy of the header being decoded (frame_header_copy)
                    var br = new Av1BitReader(payload.Span);
                    var fh = Av1FrameHeaderReader.Read(ref br, Sequence, References, temporalId, spatialId);
                    if (fh.ShowExistingFrame)
                    {
                        yield return new Av1ParsedFrame { Header = fh };
                        break;
                    }
                    fh.HeaderBytes = (br.Position + 7) >> 3;   // byte_alignment
                    _pending = fh;
                    _pendingFrame = new Av1ParsedFrame { Header = fh };
                    if (type == ObuFrame)
                    {
                        if (ReadTileGroup(tu.Span, payloadStart + fh.HeaderBytes, payloadLength - fh.HeaderBytes))
                        {
                            var done = _pendingFrame;
                            _pending = null;
                            _pendingFrame = null;
                            yield return done;
                        }
                    }
                    break;
                }
                case ObuTileGroup:
                    if (_pending == null) throw new InvalidDataException("AV1: tile group without a frame header.");
                    if (ReadTileGroup(tu.Span, payloadStart, payloadLength))
                    {
                        var done = _pendingFrame!;
                        _pending = null;
                        _pendingFrame = null;
                        yield return done;
                    }
                    break;
                default:
                    break;   // metadata, padding, tile list, reserved
            }
        }
    }

    /// <summary>tile_group_obu: adds its tiles to the pending frame; true when it held the frame's last tile.</summary>
    private bool ReadTileGroup(ReadOnlySpan<byte> tu, int start, int length)
    {
        var fh = _pending!;
        int numTiles = fh.TileCols * fh.TileRows;
        var br = new Av1BitReader(tu.Slice(start, length));
        int tgStart = 0, tgEnd = numTiles - 1;
        if (numTiles > 1 && br.ReadFlag())
        {
            int tileBits = fh.TileColsLog2 + fh.TileRowsLog2;
            tgStart = (int)br.ReadBits(tileBits);
            tgEnd = (int)br.ReadBits(tileBits);
        }
        int pos = start + ((br.Position + 7) >> 3);
        int end = start + length;
        for (int tileNum = tgStart; tileNum <= tgEnd; tileNum++)
        {
            int size;
            if (tileNum == tgEnd) size = end - pos;
            else
            {
                size = 0;
                if (fh.TileSizeBytes > end - pos) throw new InvalidDataException($"AV1: the size of tile {tileNum} runs past its tile group.");
                for (int i = 0; i < fh.TileSizeBytes; i++) size |= tu[pos + i] << (8 * i);
                size += 1;
                pos += fh.TileSizeBytes;
            }
            if (size <= 0 || size > end - pos) throw new InvalidDataException($"AV1: tile {tileNum} size {size} runs past its tile group.");
            _pendingFrame!.Tiles.Add(new Av1TileData(tileNum, pos, size));
            pos += size;
        }
        return tgEnd == numTiles - 1;
    }

    private static (int Type, int TemporalId, int SpatialId, bool HasExt, int PayloadStart, int PayloadLength) ReadObuHeader(ReadOnlySpan<byte> d, int pos)
    {
        int h = d[pos];
        if ((h & 0x80) != 0) throw new InvalidDataException("AV1: obu_forbidden_bit set.");
        int type = (h >> 3) & 15;
        bool ext = ((h >> 2) & 1) != 0;
        bool hasSize = ((h >> 1) & 1) != 0;
        int p = pos + 1;
        int temporalId = 0, spatialId = 0;
        if (ext)
        {
            if (p >= d.Length) throw new InvalidDataException("AV1: an OBU header is cut off.");
            int e = d[p++];
            temporalId = e >> 5;
            spatialId = (e >> 3) & 3;
        }
        int size;
        if (hasSize)
        {
            long v = 0;
            for (int i = 0; i < 8; i++)
            {
                if (p >= d.Length) throw new InvalidDataException("AV1: the size of an OBU is cut off.");
                int b = d[p++];
                v |= (long)(b & 0x7F) << (7 * i);
                if ((b & 0x80) == 0) break;
            }
            // (not p + v > d.Length: a size near 2^31 would wrap)
            if (v > d.Length - p) throw new InvalidDataException($"AV1: OBU of {v} bytes runs past the temporal unit.");
            size = (int)v;
        }
        else
        {
            size = d.Length - p;
        }
        return (type, temporalId, spatialId, ext, p, size);
    }
}

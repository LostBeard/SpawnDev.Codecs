// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Parse Ogg pages from a byte span. Each page is validated against its
// stored CRC-32 (the CRC field itself is zeroed during computation).

namespace SpawnDev.Codecs.Container.Ogg;

/// <summary>
/// Parses Ogg pages. Supports both single-page parsing at a given offset
/// (<see cref="ParseAt"/>) and iterative parsing across a multi-page buffer
/// (<see cref="EnumeratePages"/>).
/// </summary>
public static class OggPageReader
{
    /// <summary>
    /// Parse the Ogg page starting at byte offset 0 of <paramref name="data"/>.
    /// Validates the 4-byte "OggS" capture pattern, the version byte, the
    /// segment table, and the CRC-32 over the page contents.
    /// </summary>
    public static OggPage ParseAt(ReadOnlySpan<byte> data)
        => TryParseAt(data, out string error) ?? throw new InvalidDataException(error);

    /// <summary>As <see cref="ParseAt"/>; null and what is wrong if there is no whole page.</summary>
    private static OggPage? TryParseAt(ReadOnlySpan<byte> data, out string error)
    {
        error = "";
        if (data.Length < OggConstants.FixedHeaderLength)
            return Wrong("Ogg page header truncated (<27 bytes).", out error);
        for (int i = 0; i < 4; i++)
            if (data[i] != OggConstants.CapturePattern[i])
                return Wrong(
                    $"Ogg capture pattern mismatch at offset {i}: expected '{(char)OggConstants.CapturePattern[i]}' (0x{OggConstants.CapturePattern[i]:X2}), got 0x{data[i]:X2}.", out error);
        byte version = data[4];
        if (version != OggConstants.Version)
            return Wrong($"Ogg page version must be 0, got {version}.", out error);
        byte headerType = data[5];
        long granulePos = ReadInt64Le(data.Slice(6, 8));
        uint serial = ReadUInt32Le(data.Slice(14, 4));
        uint pageSeq = ReadUInt32Le(data.Slice(18, 4));
        uint storedCrc = ReadUInt32Le(data.Slice(22, 4));
        int segmentCount = data[26];

        if (data.Length < OggConstants.FixedHeaderLength + segmentCount)
            return Wrong("Ogg page segment table truncated.", out error);
        var segLens = new byte[segmentCount];
        int payloadLength = 0;
        for (int i = 0; i < segmentCount; i++)
        {
            segLens[i] = data[OggConstants.FixedHeaderLength + i];
            payloadLength += segLens[i];
        }

        int headerBytes = OggConstants.FixedHeaderLength + segmentCount;
        if (data.Length < headerBytes + payloadLength)
            return Wrong(
                $"Ogg page payload truncated: expected {payloadLength} bytes, have {data.Length - headerBytes}.", out error);

        var payload = data.Slice(headerBytes, payloadLength).ToArray();

        // CRC-32: compute over the whole page with the 4-byte CRC field zeroed.
        int totalBytes = headerBytes + payloadLength;
        uint actualCrc = OggCrc32.Compute(data[26..totalBytes], OggCrc32.Compute([0, 0, 0, 0], OggCrc32.Compute(data[..22])));
        if (actualCrc != storedCrc)
            return Wrong(
                $"Ogg page CRC-32 mismatch: stored 0x{storedCrc:X8}, computed 0x{actualCrc:X8}.", out error);

        return new OggPage
        {
            HeaderType = headerType,
            GranulePosition = granulePos,
            BitstreamSerial = serial,
            PageSequence = pageSeq,
            Crc = storedCrc,
            SegmentLengths = segLens,
            Payload = payload,
            TotalPageBytes = totalBytes,
        };
    }

    private static OggPage? Wrong(string what, out string error)
    {
        error = what;
        return null;
    }

    /// <summary>The whole pages of <paramref name="data"/>, in order, without what is between them: damaged pages, the end of a file that was cut off, other data.</summary>
    internal static IEnumerable<OggPage> EnumerateWholePages(byte[] data)
    {
        int at = 0;
        while (true)
        {
            int next = data.AsSpan(at).IndexOf("OggS"u8);
            if (next < 0) yield break;
            at += next;
            var page = TryParseAt(data.AsSpan(at), out _);
            if (page != null) yield return page;
            at += page?.TotalPageBytes ?? 4;
        }
    }

    /// <summary>Iterate over every Ogg page in <paramref name="data"/>, in order.</summary>
    public static IEnumerable<OggPage> EnumeratePages(byte[] data)
    {
        int offset = 0;
        while (offset < data.Length)
        {
            var page = ParseAt(data.AsSpan(offset));
            yield return page;
            offset += page.TotalPageBytes;
        }
    }

    private static long ReadInt64Le(ReadOnlySpan<byte> s)
    {
        long v = 0;
        for (int i = 0; i < 8; i++) v |= (long)s[i] << (8 * i);
        return v;
    }

    private static uint ReadUInt32Le(ReadOnlySpan<byte> s)
    {
        uint v = 0;
        for (int i = 0; i < 4; i++) v |= (uint)s[i] << (8 * i);
        return v;
    }
}

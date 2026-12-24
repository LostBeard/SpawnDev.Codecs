// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// What a JPEG file says besides its picture: the marker segments. The walk from marker to marker runs on the accelerator
// (SegmentTableKernel, one bounded launch after the other; entropy-coded data is passed over with the per-chunk summaries of
// JpegKernels.EcsSummary); only the wanted segments, small blobs, are read back.

using System.Buffers.Binary;
using System.Text;
using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>What a JPEG file says besides its picture. Null: the file does not have it, or not whole.</summary>
/// <param name="IccProfile">The ICC profile, put together from its segments. Null when one of them is missing or twice there, as in libjpeg-turbo.</param>
/// <param name="Exif">The first EXIF block, from its TIFF header on.</param>
/// <param name="Xmp">The XMP packet (UTF-8).</param>
/// <param name="ExtendedXmp">The second XMP packet, for what does not fit into one segment, which <paramref name="Xmp"/> names by its digest (xmpNote:HasExtendedXMP).</param>
/// <param name="Photoshop">Photoshop's image resources (APP13): a list of "8BIM" blocks.</param>
/// <param name="Comments">The comments, as UTF-8 or, where that is not valid, Latin-1.</param>
/// <param name="Density">The two density numbers of the JFIF header.</param>
/// <param name="DensityUnit">Their unit.</param>
/// <param name="AdobeTransform">What the Adobe marker says of the colours: 0 none (RGB or CMYK), 1 YCbCr, 2 YCCK.</param>
public sealed record JpegMetadata(byte[]? IccProfile, byte[]? Exif, byte[]? Xmp, byte[]? ExtendedXmp, byte[]? Photoshop, IReadOnlyList<string> Comments,
    (int X, int Y)? Density, JpegDensityUnit DensityUnit, int? AdobeTransform)
{
    internal const string ExifKey = "Exif\0\0", XmpKey = "http://ns.adobe.com/xap/1.0/\0", ExtendedXmpKey = "http://ns.adobe.com/xmp/extension/\0",
        IccKey = "ICC_PROFILE\0", PhotoshopKey = "Photoshop 3.0\0";

    /// <summary>Pixels per inch across as the JFIF header has them; 0 when it is missing or only gives the shape of a pixel (cameras put theirs into <see cref="Exif"/>).</summary>
    public double DotsPerInchX => PerInch(Density?.X);

    /// <summary>Pixels per inch down, see <see cref="DotsPerInchX"/>.</summary>
    public double DotsPerInchY => PerInch(Density?.Y);

    /// <summary>The IPTC data (IPTC-IIM records: caption, author, keywords) of the Photoshop resources.</summary>
    public byte[]? Iptc => PhotoshopResource(0x0404);

    /// <summary>
    /// A copy of an EXIF block whose Orientation entry says <paramref name="orientation"/> (1 to 8), for pixels that were turned since; the block itself when it has no
    /// such entry.
    /// </summary>
    public static byte[] ExifWithOrientation(byte[] exif, int orientation)
    {
        ArgumentNullException.ThrowIfNull(exif);
        if (orientation is < 1 or > 8) throw new ArgumentOutOfRangeException(nameof(orientation), "An orientation is 1 to 8.");
        if (exif.Length < 10 || (exif[0], exif[1]) is not ((0x49, 0x49) or (0x4D, 0x4D))) return exif;
        bool little = exif[0] == 0x49;
        int Short(byte[] b, long at) => little ? b[at] | b[at + 1] << 8 : b[at] << 8 | b[at + 1];
        long directory = little ? BinaryPrimitives.ReadUInt32LittleEndian(exif.AsSpan(4)) : BinaryPrimitives.ReadUInt32BigEndian(exif.AsSpan(4));
        if (directory < 8 || directory + 2 > exif.Length) return exif;
        for (long k = 0, at = directory + 2; k < Short(exif, directory) && at + 12 <= exif.Length; k++, at += 12)
            if (Short(exif, at) == 0x0112 && Short(exif, at + 2) == 3)
            {
                byte[] copy = (byte[])exif.Clone();
                (copy[at + 8], copy[at + 9]) = little ? ((byte)orientation, (byte)0) : ((byte)0, (byte)orientation);
                return copy;
            }
        return exif;
    }

    /// <summary>One of the Photoshop resources by its number, or null.</summary>
    public byte[]? PhotoshopResource(int id)
    {
        if (Photoshop is not { } all) return null;
        int at = 0;
        while (at + 12 <= all.Length)
        {
            // a signature, the number, a name (its length in a byte, padded to an even size), the size, the data (padded to an even size)
            int name = 1 + all[at + 6], size = at + 6 + name + (name & 1);
            if (size + 4 > all.Length) return null;
            long length = BinaryPrimitives.ReadUInt32BigEndian(all.AsSpan(size));
            if (size + 4 + length > all.Length) return null;
            if (all.AsSpan(at, 4).SequenceEqual("8BIM"u8) && BinaryPrimitives.ReadUInt16BigEndian(all.AsSpan(at + 4)) == id) return all.AsSpan(size + 4, (int)length).ToArray();
            at = (int)Math.Min(all.Length, size + 4 + length + (length & 1));
        }
        return null;
    }

    private double PerInch(int? density) => density is { } d ? DensityUnit switch { JpegDensityUnit.PerInch => d, JpegDensityUnit.PerCentimetre => d * 2.54, _ => 0 } : 0;

    /// <summary>The metadata in a file's segments.</summary>
    internal static JpegMetadata From(IEnumerable<(byte Marker, byte[] Data)> segments)
    {
        byte[]? exif = null, xmp = null;
        (int, int)? density = null;
        var unit = JpegDensityUnit.AspectRatio;
        int? adobe = null;
        var comments = new List<string>();
        List<byte[]> icc = new(), extended = new(), photoshop = new();
        foreach (var (marker, data) in segments)
        {
            bool Is(string key) => data.Length >= key.Length && Encoding.ASCII.GetBytes(key).AsSpan().SequenceEqual(data.AsSpan(0, key.Length));
            if (marker == 0xFE) comments.Add(Text(data));
            else if (marker == 0xE0 && density == null && data.Length >= 14 && Is("JFIF\0"))
            {
                density = (BinaryPrimitives.ReadUInt16BigEndian(data.AsSpan(8)), BinaryPrimitives.ReadUInt16BigEndian(data.AsSpan(10)));
                if (data[7] <= 2) unit = (JpegDensityUnit)data[7];
            }
            else if (marker == 0xE1 && Is(ExifKey)) exif ??= data[ExifKey.Length..];
            else if (marker == 0xE1 && Is(XmpKey)) xmp ??= data[XmpKey.Length..];
            else if (marker == 0xE1 && Is(ExtendedXmpKey)) extended.Add(data);
            else if (marker == 0xE2 && Is(IccKey)) icc.Add(data);
            else if (marker == 0xED && Is(PhotoshopKey)) photoshop.Add(data[PhotoshopKey.Length..]);
            else if (marker == 0xEE && data.Length >= 12 && Is("Adobe")) adobe = data[11];
        }
        return new(Profile(icc), exif, xmp, Extended(xmp, extended), photoshop.Count == 0 ? null : photoshop.SelectMany(p => p).ToArray(), comments, density, unit, adobe);
    }

    private static string Text(byte[] data)
    {
        try { return new UTF8Encoding(false, throwOnInvalidBytes: true).GetString(data); }
        catch (ArgumentException) { return Encoding.Latin1.GetString(data); }
    }

    /// <summary>The profile from its parts: each has its number, from 1 on, and how many there are.</summary>
    private static byte[]? Profile(List<byte[]> parts)
    {
        const int head = 14;
        if (parts.Count == 0 || parts.Any(p => p.Length < head || p[13] != parts.Count)) return null;
        var sorted = parts.OrderBy(p => p[12]).ToList();
        for (int i = 0; i < sorted.Count; i++)
            if (sorted[i][12] != i + 1) return null;
        return sorted.SelectMany(p => p.Skip(head)).ToArray();
    }

    /// <summary>The digest by which an XMP packet names its extended one (32 hexadecimal digits), or null.</summary>
    internal static string? ExtendedXmpDigest(byte[]? xmp)
    {
        if (xmp == null) return null;
        ReadOnlySpan<byte> name = "HasExtendedXMP"u8, rest = xmp;
        int at = rest.IndexOf(name);
        if (at < 0) return null;
        // an attribute's value or an element's content
        rest = rest[(at + name.Length)..].TrimStart(" \t\r\n=>\"'"u8);
        if (rest.Length < 32) return null;
        string digest = Encoding.ASCII.GetString(rest[..32]);
        return digest.All(char.IsAsciiHexDigit) ? digest : null;
    }

    /// <summary>The extended packet from its parts: each has the digest, the size of the whole and its place in it.</summary>
    private static byte[]? Extended(byte[]? xmp, List<byte[]> parts)
    {
        int head = ExtendedXmpKey.Length;
        if (ExtendedXmpDigest(xmp) is not { } digest) return null;
        var mine = parts.Where(p => p.Length >= head + 40 && Encoding.ASCII.GetString(p, head, 32).Equals(digest, StringComparison.OrdinalIgnoreCase))
            .Select(p => (Size: BinaryPrimitives.ReadUInt32BigEndian(p.AsSpan(head + 32)), At: BinaryPrimitives.ReadUInt32BigEndian(p.AsSpan(head + 36)), Part: p)).OrderBy(p => p.At).ToList();
        if (mine.Count == 0 || mine.Any(p => p.Size != mine[0].Size) || mine.Sum(p => (long)p.Part.Length - head - 40) < mine[0].Size) return null;
        var whole = new byte[mine[0].Size];
        long known = 0;
        foreach (var (size, at, part) in mine)
        {
            int length = part.Length - head - 40;
            if (at > known || at + (long)length > size) return null;   // a gap, or more than there is
            part.AsSpan(head + 40).CopyTo(whole.AsSpan((int)at));
            known = Math.Max(known, at + (long)length);
        }
        return known == whole.Length ? whole : null;
    }
}

/// <summary>Finds the marker segments of a file.</summary>
internal sealed class JpegSegmentKernels
{
    /// <summary>The table: where the walk is, how far it is (<see cref="Start"/> .. <see cref="Finished"/>), the segments the last launch found, a <see cref="JpegError"/>; then marker, offset and length of each.</summary>
    public const int Position = 0, Phase = 1, Count = 2, Error = 3, Entries = 4, EntryInts = 3;
    /// <summary><see cref="Phase"/>: not begun, before the first scan, after it, done.</summary>
    public const int Start = 0, Headers = 1, Scans = 2, Finished = 3;
    /// <summary>Segments one launch may find.</summary>
    public const int PerLaunch = 256;
    public const int TableInts = Entries + PerLaunch * EntryInts;

    private Action<Index1D, ArrayView<byte>, int, ArrayView<int>> _summary = null!;
    private Action<Index1D, ArrayView<byte>, int, ArrayView<int>, ArrayView<int>> _walk = null!;
    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegSegmentKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the two kernels once: reading metadata takes none of those that decode pictures.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _summary = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, int, ArrayView<int>>(JpegKernels.EcsSummaryKernel),
            async () => _walk = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, int, ArrayView<int>, ArrayView<int>>(SegmentTableKernel));
    }

    /// <summary>Where entropy-coded data ends in each chunk of the file (<see cref="JpegKernels.ChunkWorkInts"/> ints).</summary>
    public void Summarize(ArrayView<byte> file, int fileLength, ArrayView<int> summary)
        => _summary((fileLength + JpegKernels.EcsChunk - 1) / JpegKernels.EcsChunk, file, fileLength, summary);

    /// <summary>One launch of the walk; the caller zeroes <see cref="Phase"/> before the first and launches until it reads <see cref="Finished"/> or an error.</summary>
    public void Walk(ArrayView<byte> file, int fileLength, ArrayView<int> summary, ArrayView<int> table) => _walk(1, file, fileLength, summary, table);

    private static void SegmentTableKernel(Index1D _, ArrayView<byte> file, int fileLen, ArrayView<int> summary, ArrayView<int> table)
    {
        int phase = table[Phase], pos = table[Position], count = 0, error = 0, cost = 0, restarts = 0;
        if (phase == Start)
        {
            phase = Headers;
            pos = 2;
            bool jpeg = false;
            if (fileLen >= 2) jpeg = (file[0] == 0xFF) & (file[1] == 0xD8);
            if (!jpeg) error = (int)JpegError.NotJpeg;
        }
        while ((error == 0) & (phase != Finished) & (count < PerLaunch) & (cost < JpegKernels.ScanBudget))
        {
            cost++;
            int marker = -1, length = 0;
            bool cut = pos + 2 > fileLen;
            if (!cut)
                if (file[pos] == 0xFF) marker = file[pos + 1];
            if (marker == 0xFF) pos++;   // a fill byte
            else if ((marker == 0x01) | ((marker >= 0xD0) & (marker <= 0xD7))) pos += 2;   // markers without a segment
            else if (marker == 0xD9) phase = Finished;
            else
            {
                bool known = (marker > 0) & (marker != 0xD8);
                if (known)
                {
                    if (pos + 4 <= fileLen) length = JpegKernels.Be16(file, pos + 2);
                    else cut = true;
                    if (pos + 2 + length > fileLen) cut = true;
                }
                if (cut | (length < 2))
                {
                    // After a scan the picture is there: whatever follows it does not count. Before, the file is damaged.
                    if (phase == Scans) phase = Finished;
                    else error = cut ? (int)JpegError.TruncatedHeaders : (int)JpegError.BadMarker;
                }
                else
                {
                    int entry = Entries + count * EntryInts;
                    table[entry] = marker;
                    table[entry + 1] = pos + 4;
                    table[entry + 2] = length - 2;
                    count++;
                    pos += 2 + length;
                    if (marker == 0xDA)
                    {
                        phase = Scans;
                        pos = JpegKernels.FindEntropyEnd(file, pos, fileLen, ref restarts, summary, ref cost);
                    }
                }
            }
        }
        table[Position] = pos;
        table[Phase] = phase;
        table[Count] = count;
        table[Error] = error;
    }
}

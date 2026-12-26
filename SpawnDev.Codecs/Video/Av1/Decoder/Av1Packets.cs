// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// AV1 packets (temporal units) from a container: IVF (FourCC AV01), WebM / Matroska (V_AV1) and MP4 (an 'av01' track;
// plain sample tables or fragmented moof / trun). Container metadata only: each packet is the stored bytes. The
// configuration OBUs of the codec configuration (av1C: the sequence header) come first as their own packet, so a file
// whose first sample omits the sequence header still decodes.

using SpawnDev.Codecs.Container.Ivf;
using SpawnDev.Codecs.Container.Matroska;

namespace SpawnDev.Codecs.Video.Av1.Decoder;

/// <summary>Reads the AV1 packets of an IVF, WebM / Matroska or MP4 file.</summary>
public static class Av1Packets
{
    /// <summary>The file's AV1 packets in decode order (the av1C configuration OBUs first when the container has them).</summary>
    public static IEnumerable<byte[]> ReadFile(byte[] file)
    {
        ArgumentNullException.ThrowIfNull(file);
        if (file.Length >= 4 && file[0] == (byte)'D' && file[1] == (byte)'K' && file[2] == (byte)'I' && file[3] == (byte)'F')
        {
            var header = IvfReader.ParseHeader(file);
            if (header.FourCc != "AV01") throw new InvalidDataException($"IVF FourCC {header.FourCc} is not AV01.");
            foreach (var f in IvfReader.EnumerateFrames(file)) yield return f.Data.ToArray();
            yield break;
        }
        if (file.Length >= 4 && file[0] == 0x1A && file[1] == 0x45 && file[2] == 0xDF && file[3] == 0xA3)
        {
            var mkv = new MatroskaContainer(new MemoryStream(file, writable: false));
            var track = mkv.Tracks.FirstOrDefault(t => t.CodecId == "V_AV1")
                ?? throw new InvalidDataException("No V_AV1 track in the file.");
            var config = ConfigObus(track.CodecPrivate);
            if (config != null) yield return config;
            foreach (var f in mkv.Frames)
                if (f.TrackNumber == track.TrackNumber) yield return f.Data;
            yield break;
        }
        if (file.Length >= 8 && file[4] == (byte)'f' && file[5] == (byte)'t' && file[6] == (byte)'y' && file[7] == (byte)'p')
        {
            foreach (var p in Mp4.ReadAv1(file)) yield return p;
            yield break;
        }
        throw new InvalidDataException("Not an IVF, WebM / Matroska or MP4 file.");
    }

    /// <summary>The configOBUs of an AV1CodecConfigurationRecord (av1C, 4 bytes then the OBUs), or null.</summary>
    internal static byte[]? ConfigObus(byte[]? av1C)
        => av1C == null || av1C.Length <= 4 ? null : av1C.AsSpan(4).ToArray();

    /// <summary>MP4 (ISO BMFF) AV1 samples.</summary>
    internal static class Mp4
    {
        private static uint U32(ReadOnlySpan<byte> d, long at) => (uint)(d[(int)at] << 24 | d[(int)at + 1] << 16 | d[(int)at + 2] << 8 | d[(int)at + 3]);
        private static ulong U64(ReadOnlySpan<byte> d, long at) => (ulong)U32(d, at) << 32 | U32(d, at + 4);
        private static string Type(ReadOnlySpan<byte> d, long at) => System.Text.Encoding.ASCII.GetString(d.Slice((int)at, 4));

        /// <summary>The boxes in [start, end): (type, payload start, end).</summary>
        private static List<(string Type, long Start, long End)> Boxes(ReadOnlySpan<byte> d, long start, long end)
        {
            var list = new List<(string, long, long)>();
            long at = start;
            while (at + 8 <= end)
            {
                long size = U32(d, at);
                string type = Type(d, at + 4);
                long header = 8;
                if (size == 1) { size = (long)U64(d, at + 8); header = 16; }
                else if (size == 0) size = end - at;
                if (size < header || size > end - at) throw new InvalidDataException($"MP4: box '{type}' at {at} is truncated.");
                list.Add((type, at + header, at + size));
                at += size;
            }
            return list;
        }

        private static (string Type, long Start, long End)? Child(ReadOnlySpan<byte> d, (string Type, long Start, long End) box, string type)
        {
            foreach (var b in Boxes(d, box.Start, box.End)) if (b.Type == type) return b;
            return null;
        }

        public static List<byte[]> ReadAv1(byte[] file)
        {
            var d = file.AsSpan();
            var top = Boxes(d, 0, file.Length);
            var moov = top.FirstOrDefault(b => b.Type == "moov");
            if (moov.Type == null) throw new InvalidDataException("MP4: no moov box.");
            // the first track whose sample description is 'av01'
            foreach (var trak in Boxes(d, moov.Start, moov.End).Where(b => b.Type == "trak"))
            {
                var tkhd = Child(d, trak, "tkhd");
                var mdia = Child(d, trak, "mdia");
                var minf = mdia == null ? null : Child(d, mdia.Value, "minf");
                var stbl = minf == null ? null : Child(d, minf.Value, "stbl");
                var stsd = stbl == null ? null : Child(d, stbl.Value, "stsd");
                if (tkhd == null || stsd == null) continue;
                // stsd: version / flags, entry count, then sample entries
                var entries = Boxes(d, stsd.Value.Start + 8, stsd.Value.End);
                if (entries.Count == 0 || entries[0].Type != "av01") continue;
                var entry = entries[0];
                // VisualSampleEntry: 6 reserved, data reference index, 16 pre-defined / reserved, width, height,
                // resolutions, reserved, frame count, compressor name (32), depth, pre-defined = 78 bytes, then boxes
                byte[]? config = null;
                foreach (var b in Boxes(d, entry.Start + 78, entry.End))
                    if (b.Type == "av1C") config = ConfigObus(d.Slice((int)b.Start, (int)(b.End - b.Start)).ToArray());
                uint trackId = U32(d, tkhd.Value.Start + (d[(int)tkhd.Value.Start] == 1 ? 20 : 12));
                var packets = new List<byte[]>();
                if (config != null) packets.Add(config);
                ReadSampleTable(d, stbl!.Value, packets);
                ReadFragments(d, top, trackId, packets);
                return packets;
            }
            throw new InvalidDataException("MP4: no av01 track.");
        }

        /// <summary>The samples of a plain sample table (stsz, stsc, stco / co64).</summary>
        private static void ReadSampleTable(ReadOnlySpan<byte> d, (string Type, long Start, long End) stbl, List<byte[]> packets)
        {
            var stsz = Child(d, stbl, "stsz");
            var stsc = Child(d, stbl, "stsc");
            var stco = Child(d, stbl, "stco");
            var co64 = Child(d, stbl, "co64");
            if (stsz == null || stsc == null || (stco == null && co64 == null)) return;
            uint fixedSize = U32(d, stsz.Value.Start + 4);
            int sampleCount = (int)U32(d, stsz.Value.Start + 8);
            if (sampleCount == 0) return;
            int chunkCount = (int)U32(d, (stco ?? co64)!.Value.Start + 4);
            int stscEntries = (int)U32(d, stsc.Value.Start + 4);
            int sample = 0;
            for (int e = 0; e < stscEntries && sample < sampleCount; e++)
            {
                long at = stsc.Value.Start + 8 + 12L * e;
                int firstChunk = (int)U32(d, at) - 1, perChunk = (int)U32(d, at + 4);
                int lastChunk = e + 1 < stscEntries ? (int)U32(d, at + 12) - 1 : chunkCount;
                for (int c = firstChunk; c < lastChunk && sample < sampleCount; c++)
                {
                    long offset = stco != null ? U32(d, stco.Value.Start + 8 + 4L * c) : (long)U64(d, co64!.Value.Start + 8 + 8L * c);
                    for (int s = 0; s < perChunk && sample < sampleCount; s++, sample++)
                    {
                        int size = (int)(fixedSize != 0 ? fixedSize : U32(d, stsz.Value.Start + 12 + 4L * sample));
                        packets.Add(d.Slice((int)offset, size).ToArray());
                        offset += size;
                    }
                }
            }
        }

        /// <summary>The samples of a fragmented file (moof / traf / tfhd / trun) for the track.</summary>
        private static void ReadFragments(ReadOnlySpan<byte> d, List<(string Type, long Start, long End)> top, uint trackId, List<byte[]> packets)
        {
            // the track's default sample size (mvex / trex)
            uint trexSize = 0;
            var moov = top.First(b => b.Type == "moov");
            var mvex = Child(d, moov, "mvex");
            if (mvex != null)
                foreach (var trex in Boxes(d, mvex.Value.Start, mvex.Value.End).Where(b => b.Type == "trex"))
                    if (U32(d, trex.Start + 4) == trackId) trexSize = U32(d, trex.Start + 16);
            foreach (var moof in top.Where(b => b.Type == "moof"))
            {
                long moofStart = moof.Start - 8;
                foreach (var traf in Boxes(d, moof.Start, moof.End).Where(b => b.Type == "traf"))
                {
                    var tfhd = Child(d, traf, "tfhd");
                    if (tfhd == null || U32(d, tfhd.Value.Start + 4) != trackId) continue;
                    uint tf = U32(d, tfhd.Value.Start) & 0xFFFFFF;
                    long p = tfhd.Value.Start + 8;
                    long baseOffset = moofStart;   // default-base-is-moof (and the usual case)
                    if ((tf & 0x1) != 0) { baseOffset = (long)U64(d, p); p += 8; }
                    if ((tf & 0x2) != 0) p += 4;   // sample description index
                    if ((tf & 0x8) != 0) p += 4;   // default duration
                    uint defaultSize = trexSize;
                    if ((tf & 0x10) != 0) { defaultSize = U32(d, p); p += 4; }
                    long next = baseOffset;
                    foreach (var trun in Boxes(d, traf.Start, traf.End).Where(b => b.Type == "trun"))
                    {
                        uint rf = U32(d, trun.Start) & 0xFFFFFF;
                        int count = (int)U32(d, trun.Start + 4);
                        long q = trun.Start + 8;
                        long offset = next;
                        if ((rf & 0x1) != 0) { offset = baseOffset + (int)U32(d, q); q += 4; }
                        if ((rf & 0x4) != 0) q += 4;   // first sample flags
                        for (int s = 0; s < count; s++)
                        {
                            if ((rf & 0x100) != 0) q += 4;   // duration
                            uint size = defaultSize;
                            if ((rf & 0x200) != 0) { size = U32(d, q); q += 4; }
                            if ((rf & 0x400) != 0) q += 4;   // flags
                            if ((rf & 0x800) != 0) q += 4;   // composition offset
                            packets.Add(d.Slice((int)offset, (int)size).ToArray());
                            offset += size;
                        }
                        next = offset;
                    }
                }
            }
        }
    }
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// JpegDecoderGpu.ReadMetadataAsync / ReadSegmentsAsync and the metadata of JpegEncodeOptions, against a file of Pillow's (TestData/JpegMeta, scripts/images/
// make_jpeg_meta_fixtures.py), files put together here the way other programs write them, and our own encoder's.

using System.Buffers.Binary;
using System.Text;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string JpegMetaPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.JpegMeta.";

    /// <summary>A marker segment as it is in a file.</summary>
    private static byte[] JpegSegment(byte marker, params byte[][] parts)
    {
        byte[] data = parts.SelectMany(p => p).ToArray();
        return [0xFF, marker, (byte)((data.Length + 2) >> 8), (byte)(data.Length + 2), .. data];
    }

    private static byte[] BigEndian(int v) => [(byte)(v >> 24), (byte)(v >> 16), (byte)(v >> 8), (byte)v];

    /// <summary>A Photoshop resource: signature, number, name, size, data, each padded to an even size.</summary>
    private static byte[] PhotoshopBlock(int id, string name, byte[] data)
    {
        byte[] title = [(byte)name.Length, .. Encoding.ASCII.GetBytes(name)];
        if (title.Length % 2 != 0) title = [.. title, 0];
        return [.. "8BIM"u8, (byte)(id >> 8), (byte)id, .. title, .. BigEndian(data.Length), .. data, .. new byte[data.Length % 2]];
    }

    /// <summary>What Pillow wrote, what other programs may write (parts out of order, fill bytes, segments behind the scan), what is not whole, and files that are damaged.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task JpegDecoderGpu_Metadata_ReadsWhatOtherProgramsWrite()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new JpegDecoderGpu(acc);
            byte[] pillow = ReadEmbedded(JpegMetaPrefix + "pillow.jpg");
            var m = await dec.ReadMetadataAsync(pillow);
            EqualBytes(ReadEmbedded(JpegMetaPrefix + "pillow.exif"), m.Exif ?? [], "Pillow's EXIF");
            EqualBytes(ReadEmbedded(JpegMetaPrefix + "pillow.xmp"), m.Xmp ?? [], "Pillow's XMP");
            EqualBytes(ReadEmbedded(JpegMetaPrefix + "pillow.icc"), m.IccProfile ?? [], "Pillow's profile");
            Equal("made by Pillow: ü", string.Join('|', m.Comments), "Pillow's comment");
            Equal((300, 299), m.Density!.Value, "density");
            Equal(300.0, m.DotsPerInchX, "dots per inch across");
            Equal(299.0, m.DotsPerInchY, "dots per inch down");
            Equal(true, m.ExtendedXmp == null && m.Photoshop == null && m.Iptc == null && m.AdobeTransform == null, "nothing that is not there");
            Equal(8, (await dec.ReadInfoAsync(pillow)).Orientation, "orientation");
            // the same as the walk on the host, for every marker
            var markers = JpegMarkers(pillow);
            var segments = await dec.ReadSegmentsAsync(pillow, Enumerable.Range(0, 256).Select(i => (byte)i).ToArray());
            Equal(string.Join(' ', markers.Select(s => $"{s.Marker:X2}")) + " DA", string.Join(' ', segments.Select(s => $"{s.Marker:X2}")), "markers");
            for (int i = 0; i < markers.Count; i++) EqualBytes(markers[i].Data, segments[i].Data, $"segment {i}");

            // the picture of that file without its metadata, to put other segments into
            int scan = 2;
            var picture = new List<byte>();
            foreach (var (marker, data) in markers)
            {
                scan += 4 + data.Length;
                if (marker is >= 0xC0 and < 0xE0) picture.AddRange(JpegSegment(marker, data));
            }
            byte[] coded = pillow[scan..^2];
            byte[] File(IEnumerable<byte[]> before, params byte[][] behind) => [0xFF, 0xD8, .. before.SelectMany(b => b), .. picture, .. coded, .. behind.SelectMany(b => b), 0xFF, 0xD9];

            byte[] icc = Enumerable.Range(0, 100000).Select(i => (byte)(i * 7 >> 4)).ToArray(), extended = Enumerable.Range(0, 150001).Select(i => (byte)(i * 13 >> 5)).ToArray();
            const string digest = "0123456789ABCDEF0123456789ABCDEF", other = "FFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFF";
            byte[] xmp = Encoding.UTF8.GetBytes($"<rdf:Description xmpNote:HasExtendedXMP=\"{digest}\"/>");
            byte[] IccPart(int k, int of) => JpegSegment(0xE2, "ICC_PROFILE\0"u8.ToArray(), [(byte)(k + 1), (byte)of], icc.Skip(k * 40000).Take(40000).ToArray());
            byte[] XmpPart(string id, int at, int length) => JpegSegment(0xE1, "http://ns.adobe.com/xmp/extension/\0"u8.ToArray(), Encoding.ASCII.GetBytes(id), BigEndian(extended.Length), BigEndian(at), extended[at..(at + length)]);
            byte[] mainXmp = JpegSegment(0xE1, "http://ns.adobe.com/xap/1.0/\0"u8.ToArray(), xmp), iptc = [0x1C, 2, 120, 0, 3, (byte)'a', (byte)'b', (byte)'c', 0x1C];
            byte[] resources = [.. PhotoshopBlock(0x03ED, "", new byte[16]), .. PhotoshopBlock(0x0404, "odd", iptc), .. PhotoshopBlock(0x0425, "even", new byte[16])];
            byte[] photoshop = "Photoshop 3.0\0"u8.ToArray();
            // more segments than one launch lists, with fill bytes in front of some
            var many = Enumerable.Range(0, 600).Select(i => (byte[])[.. Enumerable.Repeat((byte)0xFF, i % 3), .. JpegSegment(0xEB, [(byte)i, (byte)(i >> 8)])]);
            byte[] file = File([IccPart(2, 3), XmpPart(digest, 100000, 50001), mainXmp, XmpPart(other, 0, 10), JpegSegment(0xED, photoshop, resources[..40]), .. many, IccPart(0, 3),
                XmpPart(digest, 0, 60000), JpegSegment(0xFE, [0xFC, (byte)'b', (byte)'e', (byte)'r']), XmpPart(digest, 60000, 40000), IccPart(1, 3), JpegSegment(0xED, photoshop, resources[40..]),
                JpegSegment(0xEE, "Adobe"u8.ToArray(), [0, 100, 0, 0, 0, 0, 1])], JpegSegment(0xFE, "behind the scan"u8.ToArray()), JpegSegment(0xFE));
            m = await dec.ReadMetadataAsync(file);
            EqualBytes(icc, m.IccProfile ?? [], "a profile in three parts, not in order");
            EqualBytes(xmp, m.Xmp ?? [], "the main XMP packet");
            EqualBytes(extended, m.ExtendedXmp ?? [], "the extended XMP packet");
            EqualBytes(resources, m.Photoshop ?? [], "Photoshop's resources over two segments");
            EqualBytes(iptc, m.Iptc ?? [], "the IPTC data");
            Equal("über|behind the scan|", string.Join('|', m.Comments), "comments: Latin-1, behind the scan, empty");
            Equal(1, m.AdobeTransform ?? -1, "Adobe's marker");
            Equal(true, m.Exif == null && m.Density == null && m.DotsPerInchX == 0, "nothing that is not there");
            var listed = await dec.ReadSegmentsAsync(file, [0xEB]);
            Equal(600, listed.Count, "segments of one kind");
            for (int i = 0; i < listed.Count; i++) EqualBytes([(byte)i, (byte)(i >> 8)], listed[i].Data, $"own segment {i}");
            // the picture is the one it was
            EqualBytes((await dec.DecodeAsync(pillow)).Pixels, (await dec.DecodeAsync(file)).Pixels, "pixels");

            // not whole: as if it were not there
            m = await dec.ReadMetadataAsync(File([IccPart(0, 3), IccPart(2, 3), mainXmp, XmpPart(digest, 0, 60000), XmpPart(digest, 100000, 50001)]));
            Equal(true, m.IccProfile == null && m.ExtendedXmp == null && m.Xmp != null, "parts missing");
            m = await dec.ReadMetadataAsync(File([IccPart(0, 3), IccPart(1, 3), IccPart(1, 3)]));
            Equal(true, m.IccProfile == null && m.Xmp == null, "a part twice");
            // damage behind the picture does not count, damage before it does
            byte[] late = File([JpegSegment(0xFE, "here"u8.ToArray())], [0xFF, 0xFE, 0x7F, 0xFF, 1, 2]);
            Equal("here", string.Join('|', (await dec.ReadMetadataAsync(late)).Comments), "a cut segment behind the scan");
            Equal("here", string.Join('|', (await dec.ReadMetadataAsync(late.AsMemory(0, late.Length - 40))).Comments), "a file that ends within the scan");
            await ThrowsAsync<ImageDecodeException>(() => dec.ReadMetadataAsync(pillow.AsMemory(0, 60)), "a file that ends within a segment");
            await ThrowsAsync<ImageDecodeException>(() => dec.ReadMetadataAsync(File([[1, 2, 3]])), "bytes between the segments");
            await ThrowsAsync<ImageDecodeException>(() => dec.ReadMetadataAsync(new byte[] { 0x89, 0x50, 0x4E, 0x47 }), "not a JPEG file");
            EqualBytes(ReadEmbedded(JpegMetaPrefix + "pillow.exif"), (await dec.ReadMetadataAsync(pillow)).Exif ?? [], "after all these");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>What a file says goes into another one whole, through the options.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task JpegEncoderGpu_WithMetadata_CarriesEverythingOver()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var enc = new JpegEncoderGpu(acc);
            using var dec = new JpegDecoderGpu(acc);
            byte[] pixels = JpegEncoderPicture("photo", 24, 16).Select(v => (byte)(v >> 8)).ToArray();
            byte[] exif = ReadEmbedded(JpegMetaPrefix + "pillow.exif"), xmp = "<a xmpNote:HasExtendedXMP='00112233445566778899aabbccddeeff'/>"u8.ToArray();
            byte[] extended = Enumerable.Range(0, 200000).Select(i => (byte)(i * 5 >> 3)).ToArray(), resources = PhotoshopBlock(0x0404, "", Enumerable.Range(0, 90001).Select(i => (byte)(i >> 6)).ToArray());
            byte[] icc = Enumerable.Range(0, 70000).Select(i => (byte)(i * 3 >> 2)).ToArray();
            var first = new JpegEncodeOptions
            {
                Exif = exif, Xmp = xmp, ExtendedXmp = extended, Photoshop = resources, IccProfile = icc, Comments = ["one", "zwei: ü"], Density = (118, 119), DensityUnit = JpegDensityUnit.PerCentimetre,
            };
            void Same(JpegMetadata m, byte[] block, string what)
            {
                EqualBytes(block, m.Exif ?? [], $"{what}: EXIF");
                EqualBytes(xmp, m.Xmp ?? [], $"{what}: XMP");
                EqualBytes(extended, m.ExtendedXmp ?? [], $"{what}: extended XMP");
                EqualBytes(resources, m.Photoshop ?? [], $"{what}: Photoshop's resources");
                Equal(90001, m.Iptc?.Length ?? 0, $"{what}: IPTC data");
                EqualBytes(icc, m.IccProfile ?? [], $"{what}: profile");
                Equal("one|zwei: ü", string.Join('|', m.Comments), $"{what}: comments");
                Equal((118, 119), m.Density!.Value, $"{what}: density");
                Equal(299.72, m.DotsPerInchX, $"{what}: dots per inch");
            }
            var read = await dec.ReadMetadataAsync(await enc.EncodeAsync(pixels, 24, 16, first));
            Same(read, exif, "the first file");
            byte[] copy = await enc.EncodeAsync(pixels, 24, 16, new JpegEncodeOptions { Quality = 50, Progressive = true, ExifOrientation = 3 }.WithMetadata(read));
            Same(await dec.ReadMetadataAsync(copy), exif, "the second file");
            Equal(8, (await dec.DecodeAsync(copy)).Info.Orientation, "orientation");
            // pixels that were turned: only the two bytes of the orientation differ
            byte[] turned = await enc.EncodeAsync(pixels, 24, 16, new JpegEncodeOptions().WithMetadata(read, upright: true)), upright = (byte[])exif.Clone();
            Equal(8, BinaryPrimitives.ReadUInt16BigEndian(upright.AsSpan(30)), "the fixture's orientation");
            upright[31] = 1;
            Same(await dec.ReadMetadataAsync(turned), upright, "the upright file");
            Equal(1, (await dec.ReadInfoAsync(turned)).Orientation, "orientation of the upright file");
            // little-endian, and blocks without the entry
            byte[] little = [0x49, 0x49, 42, 0, 8, 0, 0, 0, 1, 0, 0x12, 0x01, 3, 0, 1, 0, 0, 0, 6, 0, 0, 0, 0, 0, 0, 0];
            Equal(5, (int)JpegMetadata.ExifWithOrientation(little, 5)[18], "little-endian orientation");
            Equal(6, (int)little[18], "the block given");
            EqualBytes(little[..10], JpegMetadata.ExifWithOrientation(little[..10], 5), "a cut directory");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeAsync(pixels, 24, 16, new JpegEncodeOptions { Xmp = "<a/>"u8.ToArray(), ExtendedXmp = extended }), "an extended packet that the main one does not name");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

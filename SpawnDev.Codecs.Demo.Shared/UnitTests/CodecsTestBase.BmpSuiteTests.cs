// The rarer kinds of BMP files: the pictures of the BMP Suite, OS/2's codings, files inside files (TestData/Bmp/suite.zip, scripts/images/make_bmp_suite_fixtures.py).

using System.IO.Compression;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Bmp;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private static Dictionary<string, byte[]> BmpSuite()
    {
        using var zip = new ZipArchive(new MemoryStream(ReadEmbedded(BmpFixturePrefix + "suite.zip")));
        return zip.Entries.ToDictionary(e => e.FullName, e =>
        {
            using var s = e.Open();
            var m = new MemoryStream();
            s.CopyTo(m);
            return m.ToArray();
        });
    }

    /// <summary>The largest difference of two pictures; transparent pixels have no colour.</summary>
    private static int BmpDifference(byte[] got, byte[] want, bool wide)
    {
        if (got.Length != want.Length) return int.MaxValue;
        int most = 0, size = wide ? 8 : 4;
        for (int p = 0; p < want.Length; p += size)
        {
            int alpha = wide ? BitConverter.ToUInt16(want, p + 6) : want[p + 3];
            for (int c = 0; c < 4; c++)
                if (c == 3 || alpha != 0)
                    most = Math.Max(most, wide ? Math.Abs(BitConverter.ToUInt16(got, p + 2 * c) - BitConverter.ToUInt16(want, p + 2 * c)) : Math.Abs(got[p + c] - want[p + c]));
        }
        return most;
    }

    /// <summary>Every picture of the suite and of our own files: the right pixels, or the right reason for none.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task BmpDecoderGpu_BmpSuite_EveryFile()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new BmpDecoderGpu(acc);
            var zip = BmpSuite();
            var failures = new List<string>();
            int pictures = 0, refused = 0, deep = 0;
            foreach (string line in System.Text.Encoding.UTF8.GetString(zip["manifest.tsv"]).Split('\n').Where(l => l.Length > 0))
            {
                string[] c = line.Split('\t');
                byte[] file = zip[c[0]];
                DecodedImage got;
                try { got = await dec.DecodeAsync(file); }
                catch (ImageDecodeException e)
                {
                    refused++;
                    if (!c[1].StartsWith("! ") || !e.Message.Contains(c[1][2..])) failures.Add($"{c[0]}: {e.Message}; expected {c[1]}");
                    continue;
                }
                pictures++;
                if (c[1].StartsWith("! ")) { failures.Add($"{c[0]}: decoded; expected the refusal {c[1]}"); continue; }
                byte[] want = c[1].StartsWith("= ") ? (await dec.DecodeAsync(zip[c[1][2..]])).Pixels : zip[c[1]];
                int most = BmpDifference(got.Pixels, want, false);
                if (most > int.Parse(c[2])) failures.Add($"{c[0]}: {got.Info.Width}x{got.Info.Height}, differs by up to {most} from {c[1]}, the first at {FirstDifference(got.Pixels, want)}");
                if (got.Info != await dec.ReadInfoAsync(file)) failures.Add($"{c[0]}: ReadInfoAsync says something else");
                if (c[3] == "-") continue;
                deep++;
                var wide = await dec.DecodeAsync(file, PixelFormat.Rgba16);
                most = BmpDifference(wide.Pixels, zip[c[3]], true);
                if (most > 1 || wide.Info.BitDepth <= 8) failures.Add($"{c[0]} with 16 bits a channel: differs by up to {most} of 65535; {wide.Info.BitDepth} bits a channel");
            }
            Console.WriteLine($"[report] {pictures} pictures, {refused} files refused, {deep} pictures also with 16 bits a channel");
            True(failures.Count == 0, string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>An embedded JPEG file is what the JPEG decoder makes of it; the image decoder knows arrays of bitmaps; profiles and resolutions; launches of any size decode the same.</summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task BmpDecoderGpu_EmbeddedFiles_Metadata_AndLaunchSizes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new BmpDecoderGpu(acc);
            using var jpeg = new JpegDecoderGpu(acc);
            using var any = new ImageDecoderGpu(acc);
            var zip = BmpSuite();
            foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
            {
                var inner = await jpeg.DecodeAsync(zip["own/jpeg.jpg"], format);
                var outer = await dec.DecodeAsync(zip["own/jpeg.bmp"], format);
                Equal((ImageFormat.Bmp, 56, 40), (outer.Info.Format, outer.Info.Width, outer.Info.Height), "facts of the embedded JPEG");
                EqualBytes(inner.Pixels, outer.Pixels, $"the embedded JPEG, {format}");
            }
            var array = await any.DecodeAsync(zip["suite/x/ba-bm.bmp"]);
            EqualBytes((await any.DecodeAsync(zip["suite/g/pal8.bmp"])).Pixels, array.Pixels, "an array of bitmaps");

            var said = await dec.ReadMetadataAsync(zip["own/profile.bmp"]);
            EqualBytes(Enumerable.Range(0, 251).Select(i => (byte)i).ToArray(), said.IccProfile!, "the profile");
            True(said.LinkedProfile == null && Math.Abs(said.DotsPerInchX - 96.012) < 1e-9 && Math.Abs(said.DotsPerInchY - 192.024) < 1e-9, $"{said}");
            said = await dec.ReadMetadataAsync(zip["own/linked-profile.bmp"]);
            True(said.IccProfile == null && said.LinkedProfile == "C:\\profiles\\some.icc", $"{said}");
            said = await dec.ReadMetadataAsync(zip["suite/g/pal8os2.bmp"]);
            Equal(new BmpMetadata(null, null, 0, 0), said, "an OS/2 1.x file says nothing");
            using var enc = new BmpEncoderGpu(acc);
            byte[] ours = await enc.EncodeAsync(array.Pixels, array.Info.Width, array.Info.Height, new BmpEncodeOptions { DotsPerInch = 300, IccProfile = new byte[] { 1, 2, 3, 4, 5 } });
            said = await dec.ReadMetadataAsync(ours);
            EqualBytes(new byte[] { 1, 2, 3, 4, 5 }, said.IccProfile!, "our encoder's profile");
            True(Math.Abs(said.DotsPerInchX - 300) < 0.02 && said.DotsPerInchX == said.DotsPerInchY, $"our encoder's resolution: {said.DotsPerInchX}");

            foreach (string name in new[] { "own/huffman-wild", "own/huffman-filled-up", "own/rle24", "own/rle24-wraps" })
            {
                byte[] want = (await dec.DecodeAsync(zip[name + ".bmp"])).Pixels;
                foreach (int work in new[] { 1, 500, int.MaxValue })
                {
                    BmpKernels.RleWorkPerLaunchOverride = work;
                    try { EqualBytes(want, (await dec.DecodeAsync(zip[name + ".bmp"])).Pixels, $"{name} with {work} pixels a launch"); }
                    finally { BmpKernels.RleWorkPerLaunchOverride = null; }
                }
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

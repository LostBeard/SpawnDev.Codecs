// Tests for the texture formats beside etcpak's: BC6H (16-bit floats) both ways, BC2, signed BC4 / BC5, and BC1 with
// transparent pixels.
//
// Fixtures (TestData/BcnHalf, scripts/texture/make_bc6h_fixtures.py). Decoding: random blocks of all 14 BC6H modes and the
// four reserved ones, unsigned and signed, random BC2 / BC4 / BC5 blocks, and pictures of 37x21. The truth is Microsoft's
// texconv (DirectXTex); the script checks it with Pillow's decoder. BC2's colours are Pillow's (cut like those of our BC1 and
// BC3; texconv rounds them). Encoding: crops of two HDR photos (Poly Haven, CC0), ramps, and two pictures with negative
// values, each with the blocks of DirectXTex's encoder to beat.
//
// What can fail: BC6H's mode codes, the scattered endpoint bits, differences and their signs, unquantization and the final
// scaling, partitions and anchors, the reserved modes; signed ends (-128 is -127) and the rounding between them; in the
// encoders the ends an anchor swaps, a difference out of its range, infinities, and writes past the output (poisoned and longer).

using System.Runtime.InteropServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images.Texture;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    private const string BcnHalfPrefix = "SpawnDev.Codecs.Demo.Shared.TestData.BcnHalf.";

    private static List<BcnCase> BcnHalfCases(string kind)
    {
        var cases = new List<BcnCase>();
        foreach (var line in System.Text.Encoding.UTF8.GetString(ReadEmbedded(BcnHalfPrefix + "manifest.tsv")).Split('\n'))
        {
            var c = line.TrimEnd('\r').Split('\t');
            if (c[0] != kind) continue;
            var format = c[2] switch
            {
                "bc2" => BcnFormat.Bc2,
                "bc4s" => BcnFormat.Bc4Signed,
                "bc5s" => BcnFormat.Bc5Signed,
                "bc6hu" => BcnFormat.Bc6hUnsigned,
                "bc6hs" => BcnFormat.Bc6hSigned,
                _ => throw new Exception($"unknown format {c[2]}"),
            };
            cases.Add(new BcnCase(c[1], format, c[2], int.Parse(c[3]), int.Parse(c[4])));
        }
        return cases;
    }

    private static uint[] BcnWords(byte[] bytes) => MemoryMarshal.Cast<byte, uint>(bytes).ToArray();

    private static ushort[] BcnHalves(byte[] bytes) => MemoryMarshal.Cast<byte, ushort>(bytes).ToArray();

    private static byte[] BcnBytes(ushort[] halves) => MemoryMarshal.AsBytes(halves.AsSpan()).ToArray();

    [TestMethod(Timeout = 600000)]
    public async Task BcnDecoderGpu_FloatAndSignedFormats_MatchDirectXTex()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var dec = new BcnDecoderGpu(acc);
            var failures = new List<string>();
            var cases = BcnHalfCases("decode");
            foreach (var c in cases)
            {
                byte[] blocks = ReadEmbedded(BcnHalfPrefix + c.Name + "." + c.Ext);
                byte[] expected = Gunzip(ReadEmbedded(BcnHalfPrefix + c.Name + "." + c.Ext + ".pixels.gz"));
                using var dIn = acc.Allocate1D<byte>(blocks.Length + 13);
                DeviceTransfer.Upload(dIn.View, blocks);
                int total = expected.Length + 12;
                byte[] poison = Poison(total), all;
                if (c.Format is BcnFormat.Bc6hUnsigned or BcnFormat.Bc6hSigned)
                {
                    using var dOut = acc.Allocate1D<uint>(total / 4);
                    dOut.View.CopyFromCPU(BcnWords(poison));
                    dec.DecodeHalf(dIn.View, c.Format, c.Width, c.Height, dOut.View);
                    await acc.SynchronizeAsync();
                    uint[] words = await dOut.View.CopyToHostAsync();
                    all = MemoryMarshal.AsBytes(words.AsSpan()).ToArray();
                    ushort[] got = BcnHalves(all), want = BcnHalves(expected);
                    int at = -1;
                    for (int i = 0; i < want.Length && at < 0; i++) if (got[i] != want[i]) at = i;
                    if (at >= 0) failures.Add($"{c.Name}.{c.Ext}: x={at / 4 % c.Width} y={at / 4 / c.Width} channel {"RGBA"[at % 4]}: got {got[at]:X4}, expected {want[at]:X4}");
                }
                else
                {
                    using var dOut = acc.Allocate1D<byte>(total);
                    DeviceTransfer.Upload(dOut.View, poison);
                    dec.Decode(dIn.View, c.Format, c.Width, c.Height, dOut.View);
                    await acc.SynchronizeAsync();
                    all = await DeviceTransfer.DownloadAsync(dOut.View, total);
                    string? diff = FirstRgbaDiff(expected, all, c.Width);
                    if (diff != null) failures.Add($"{c.Name}.{c.Ext} {c.Width}x{c.Height}: {diff}");
                }
                for (int i = expected.Length; i < total; i++)
                    if (all[i] != poison[i]) { failures.Add($"{c.Name}.{c.Ext}: wrote past the picture at byte {i}"); break; }
            }
            True(cases.Count >= 10, $"only {cases.Count} fixtures");
            True(failures.Count == 0, $"{failures.Count} differences:\n" + string.Join("\n", failures));

            // The overloads for bytes of the host, and what is refused.
            var one = cases.First(c => c.Name == "edge" && c.Format == BcnFormat.Bc6hSigned);
            byte[] file = ReadEmbedded(BcnHalfPrefix + "edge.bc6hs");
            EqualBytes(Gunzip(ReadEmbedded(BcnHalfPrefix + "edge.bc6hs.pixels.gz")), await dec.DecodeHalfAsync(file, one.Format, one.Width, one.Height), "managed DecodeHalfAsync");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeAsync(file, BcnFormat.Bc6hUnsigned, 4, 4), "BC6H to RGBA8");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => dec.DecodeHalfAsync(file, BcnFormat.Bc7, 4, 4), "BC7 to floats");
            await ThrowsAsync<ArgumentException>(() => dec.DecodeHalfAsync(file.AsMemory(0, 16), one.Format, one.Width, one.Height), "short blocks");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A 16-bit float as the integer BC6H's error is measured in: infinity the largest finite one, not-a-number 0, below 0 only if signed.</summary>
    private static int HalfLevel(ushort half, bool signed)
    {
        int v = half & 0x7FFF;
        v = v > 0x7C00 ? 0 : Math.Min(v, 0x7BFF);
        return half < 0x8000 ? v : signed ? -v : 0;
    }

    /// <summary>PSNR of the colours of two RGBA16F pictures, over their bit patterns as integers (peak 31743).</summary>
    private static double PsnrHalf(ushort[] a, ushort[] b, bool signed)
    {
        double se = 0;
        for (int i = 0; i < a.Length; i++)
        {
            if (i % 4 == 3) continue;
            double d = HalfLevel(a[i], signed) - HalfLevel(b[i], signed);
            se += d * d;
        }
        return se == 0 ? 199 : 10 * Math.Log10(31743.0 * 31743.0 * (a.Length / 4 * 3) / se);
    }

    /// <summary>
    /// Every picture must come out at least 0.3 dB closer than from DirectXTex's encoder (measured with the kernels' port to
    /// Python: 0.4 to 1.6 dB). The blocks are not compared with a fixed file: the search is in floats, and GPUs round them differently.
    /// </summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnEncoderGpu_Bc6h_CloserThanDirectXTex()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            var failures = new List<string>();
            var report = new List<string>();
            var cases = BcnHalfCases("encode");
            foreach (var c in cases)
            {
                bool signed = c.Format == BcnFormat.Bc6hSigned;
                byte[] pixels = Gunzip(ReadEmbedded(BcnHalfPrefix + c.Name + ".rgba16f.gz"));
                byte[] theirs = ReadEmbedded(BcnHalfPrefix + c.Name + "." + c.Ext);
                using var dIn = acc.Allocate1D<uint>(pixels.Length / 4);
                dIn.View.CopyFromCPU(BcnWords(pixels));
                using var dOut = acc.Allocate1D<byte>(theirs.Length + 13);
                byte[] poison = Poison((int)dOut.Length);
                DeviceTransfer.Upload(dOut.View, poison);
                enc.EncodeHalf(dIn.View, c.Width, c.Height, c.Format, dOut.View);
                await acc.SynchronizeAsync();
                byte[] all = await DeviceTransfer.DownloadAsync(dOut.View, dOut.Length);
                for (int i = theirs.Length; i < all.Length; i++)
                    if (all[i] != poison[i]) { failures.Add($"{c.Name}: wrote past the blocks at byte {i}"); break; }
                byte[] ours = all.AsSpan(0, theirs.Length).ToArray();
                ushort[] source = BcnHalves(pixels);
                double ourPsnr = PsnrHalf(source, BcnHalves(await dec.DecodeHalfAsync(ours, c.Format, c.Width, c.Height)), signed);
                double refPsnr = PsnrHalf(source, BcnHalves(await dec.DecodeHalfAsync(theirs, c.Format, c.Width, c.Height)), signed);
                report.Add($"{c.Name} {c.Width}x{c.Height} {c.Format}: {ourPsnr:F3} dB, DirectXTex {refPsnr:F3}");
                if (ourPsnr < refPsnr + 0.3) failures.Add($"{c.Name}: {ourPsnr:F3} dB, DirectXTex {refPsnr:F3}");
            }
            Console.WriteLine("[report] BC6H: " + string.Join("; ", report));
            True(cases.Count >= 6, $"only {cases.Count} fixtures");
            True(failures.Count == 0, string.Join("\n", failures) + "\n" + string.Join("\n", report));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>A block of one colour comes back without loss, whatever the colour; infinities, not-a-numbers and values below 0 become what the format can hold.</summary>
    [TestMethod(Timeout = 900000)]
    public async Task BcnEncoderGpu_Bc6h_FlatBlocks_SpecialValues_OddSizes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            var random = new Random(6);
            foreach (var format in new[] { BcnFormat.Bc6hUnsigned, BcnFormat.Bc6hSigned })
            {
                bool signed = format == BcnFormat.Bc6hSigned;
                // 37x21: the blocks at the right and at the bottom are cut.
                const int w = 37, h = 21, across = (w + 3) / 4, count = across * ((h + 3) / 4);
                var colours = new ushort[count * 3];
                for (int i = 0; i < colours.Length; i++) colours[i] = (ushort)(random.Next(0x7C00) | random.Next(2) << 15);
                ushort[] special = { 0, 0, 0, 0x7BFF, 0x7BFF, 0x7BFF, 0x7C00, 0x3C00, 0x7E01, 0xFC00, 0xFE00, 0xBC00, 0x8000, 1, 0x8001, 0xFBFF, 0x03FF, 0x0400 };
                special.CopyTo(colours, 0);
                var pixels = new ushort[w * h * 4];
                for (int i = 0; i < w * h; i++)
                {
                    int block = i / w / 4 * across + i % w / 4;
                    for (int c = 0; c < 3; c++) pixels[i * 4 + c] = colours[block * 3 + c];
                    pixels[i * 4 + 3] = (ushort)random.Next(0x10000);   // alpha takes no part
                }
                byte[] blocks = await enc.EncodeHalfAsync(BcnBytes(pixels), w, h, format);
                Equal(16L * count, (long)blocks.Length, $"{format}: bytes of {w}x{h}");
                ushort[] back = BcnHalves(await dec.DecodeHalfAsync(blocks, format, w, h));
                for (int i = 0; i < pixels.Length; i++)
                {
                    int want = i % 4 == 3 ? 0x3C00 : HalfLevel(pixels[i], signed), got = i % 4 == 3 ? back[i] : HalfLevel(back[i], true);
                    True(want == got, $"{format}: x={i / 4 % w} y={i / 4 / w} channel {"RGBA"[i % 4]}: source {pixels[i]:X4}, got {back[i]:X4}, wanted level {want}");
                }
            }
            var bytes = new byte[4 * 4 * 8];
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeAsync(bytes, 4, 4, BcnFormat.Bc6hSigned), "BC6H of RGBA8");
            await ThrowsAsync<ArgumentOutOfRangeException>(() => enc.EncodeHalfAsync(bytes, 4, 4, BcnFormat.Bc1), "BC1 of floats");
            await ThrowsAsync<ArgumentException>(() => enc.EncodeHalfAsync(bytes.AsMemory(0, 100), 4, 4, BcnFormat.Bc6hUnsigned), "short picture");
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// BC2 is BC3's colour half behind 16 alphas of 4 bits. A signed block is the unsigned one of the same steps, its ends
    /// lower by 127: the unsigned blocks are etcpak's (another test), so both are checked against them.
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task BcnEncoderGpu_Bc2AndSigned_FollowFromEtcpaksBlocks()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            foreach (var c in new[] { (Name: "bbb_w4", W: 316, H: 180), (Name: "alpha", W: 64, H: 48), (Name: "noise", W: 64, H: 64), (Name: "flat", W: 64, H: 32) })
            {
                byte[] rgba = Gunzip(ReadEmbedded(BcnEncPrefix + c.Name + ".rgba.gz"));
                int across = c.W / 4;
                byte[] bc2 = await enc.EncodeAsync(rgba, c.W, c.H, BcnFormat.Bc2), bc3 = await enc.EncodeAsync(rgba, c.W, c.H, BcnFormat.Bc3);
                for (int b = 0; b < bc2.Length / 16; b++)
                {
                    True(bc2.AsSpan(b * 16 + 8, 8).SequenceEqual(bc3.AsSpan(b * 16 + 8, 8)), $"{c.Name} block {b}: BC2's colours are not BC3's");
                    for (int p = 0; p < 16; p++)
                    {
                        int alpha = rgba[((b / across * 4 + p / 4) * c.W + b % across * 4 + p % 4) * 4 + 3];
                        Equal((alpha * 15 + 127) / 255, (bc2[b * 16 + p / 2] >> (4 * (p & 1))) & 15, $"{c.Name} block {b} pixel {p}: alpha {alpha} in 4 bits");
                    }
                }

                // Bytes from -127 to 127 and the same 127 higher.
                byte[] high = rgba.Select(v => Math.Min(v, (byte)254)).ToArray(), low = high.Select(v => unchecked((byte)(v - 127))).ToArray();
                foreach (var (plain, signed, half) in new[] { (BcnFormat.Bc4, BcnFormat.Bc4Signed, 8), (BcnFormat.Bc5, BcnFormat.Bc5Signed, 8) })
                {
                    byte[] expected = await enc.EncodeAsync(high, c.W, c.H, plain), got = await enc.EncodeAsync(low, c.W, c.H, signed);
                    for (int b = 0; b < expected.Length; b += half)
                    {
                        // One value alone: the unsigned block has it in front of 0, the signed one in front of byte 0 too.
                        bool flat = expected.AsSpan(b + 1, 7).IndexOfAnyExcept((byte)0) < 0;
                        expected[b] = unchecked((byte)(expected[b] - 127));
                        if (!flat) expected[b + 1] = unchecked((byte)(expected[b + 1] - 127));
                    }
                    EqualBytes(expected, got, $"{c.Name} {signed}");
                }
                // -128 is another way to write -127.
                byte[] lowest = low.Select(v => v == 0x81 ? (byte)0x80 : v).ToArray();
                EqualBytes(await enc.EncodeAsync(low, c.W, c.H, BcnFormat.Bc4Signed), await enc.EncodeAsync(lowest, c.W, c.H, BcnFormat.Bc4Signed), $"{c.Name}: -128 for -127");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// BC1 with transparent pixels: those of an alpha below 128 and no others come back transparent black; blocks without any
    /// are BC1's; the opaque pixels beside transparent ones stay close (24.17 dB on the "alpha" picture, where DirectXTex
    /// has 22.92, and 12.11 on noise, where it has 12.87).
    /// </summary>
    [TestMethod(Timeout = 600000)]
    public async Task BcnEncoderGpu_Bc1Alpha_KeepsTransparentPixels()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            foreach (var c in new[] { (Name: "bbb_w4", W: 316, H: 180, Least: 99.0), (Name: "alpha", W: 64, H: 48, Least: 24.1), (Name: "noise", W: 64, H: 64, Least: 12.0), (Name: "flat", W: 64, H: 32, Least: 99.0) })
            {
                byte[] rgba = Gunzip(ReadEmbedded(BcnEncPrefix + c.Name + ".rgba.gz"));
                byte[] plain = await enc.EncodeAsync(rgba, c.W, c.H, BcnFormat.Bc1), blocks = await enc.EncodeAsync(rgba, c.W, c.H, BcnFormat.Bc1Alpha);
                byte[] back = await dec.DecodeAsync(blocks, BcnFormat.Bc1Alpha, c.W, c.H);
                int across = c.W / 4;
                double se = 0;
                int values = 0, mixed = 0;
                for (int b = 0; b < blocks.Length / 8; b++)
                {
                    bool any = false;
                    for (int p = 0; p < 16; p++) any |= rgba[((b / across * 4 + p / 4) * c.W + b % across * 4 + p % 4) * 4 + 3] < 128;
                    if (!any)
                    {
                        True(blocks.AsSpan(b * 8, 8).SequenceEqual(plain.AsSpan(b * 8, 8)), $"{c.Name} block {b}: opaque, and not BC1's block");
                        continue;
                    }
                    mixed++;
                    for (int p = 0; p < 16; p++)
                    {
                        int at = ((b / across * 4 + p / 4) * c.W + b % across * 4 + p % 4) * 4;
                        bool clear = rgba[at + 3] < 128;
                        Equal(clear ? 0 : 255, (int)back[at + 3], $"{c.Name} block {b} pixel {p}: alpha of a pixel that had {rgba[at + 3]}");
                        for (int k = 0; k < 3; k++)
                        {
                            if (clear) { Equal(0, (int)back[at + k], $"{c.Name} block {b} pixel {p}: a transparent pixel is black"); continue; }
                            double d = back[at + k] - rgba[at + k];
                            se += d * d;
                            values++;
                        }
                    }
                }
                double psnr = se == 0 ? 99 : 10 * Math.Log10(255.0 * 255.0 * values / se);
                Console.WriteLine($"[report] BC1 with transparency, {c.Name}: {mixed} blocks with transparent pixels, {values / 3} opaque pixels in them, {psnr:F2} dB");
                True(psnr >= c.Least, $"{c.Name}: opaque pixels beside transparent ones at {psnr:F2} dB, at least {c.Least} expected");
                if (c.Name != "bbb_w4") True(mixed >= 30, $"{c.Name}: only {mixed} blocks with transparent pixels");
            }
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Category = "BrowserOnly")]
    public async Task Bcn_Bc6h_TypedArrayOverloads()
    {
        if (!OperatingSystem.IsBrowser())
            throw new UnsupportedTestException("TypedArray overloads need a browser accelerator.");
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var enc = new BcnEncoderGpu(acc);
            using var dec = new BcnDecoderGpu(acc);
            await RunBc6hTypedArrays(enc, dec);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [System.Runtime.Versioning.SupportedOSPlatform("browser")]
    private static async Task RunBc6hTypedArrays(BcnEncoderGpu enc, BcnDecoderGpu dec)
    {
        var c = BcnHalfCases("encode").First(c => c.Name == "waves");
        byte[] pixels = Gunzip(ReadEmbedded(BcnHalfPrefix + "waves.rgba16f.gz"));
        using var js = new Uint8Array(pixels.Length);
        js.Set(pixels);
        using var blocks = await enc.EncodeHalfAsync(js, c.Width, c.Height, c.Format);
        byte[] bytes = blocks.ReadBytes();
        EqualBytes(await enc.EncodeHalfAsync(pixels, c.Width, c.Height, c.Format), bytes, "TypedArray and managed encode");
        using var back = await dec.DecodeHalfAsync(blocks, c.Format, c.Width, c.Height);
        EqualBytes(await dec.DecodeHalfAsync(bytes, c.Format, c.Width, c.Height), back.ReadBytes(), "TypedArray and managed decode");
    }
}

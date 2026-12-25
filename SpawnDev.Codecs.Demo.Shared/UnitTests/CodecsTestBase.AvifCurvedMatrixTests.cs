// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// H.273's matrices that need the transfer curve: constant luminance (10, 13), ICtCp (14) and IPT-C2 (15); and Y'D'zD'x (11), which needs none. The truth is written down here in double precision. The formulas were compared with zimg
// (FFmpeg's zscale) in linear light on 2026-12-24: equal within 1.4e-4 where zimg uses the curve the file names (BT.709's with 10 and 13, PQ with 14). zimg has neither 11 nor 15: those are H.273's equations (edition 4, 07/2024: 17 to 19, 76 to 78, 85 to 87) alone.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Images;
using SpawnDev.Codecs.Images.Avif;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using System.Security.Cryptography;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    // the curves with 1 as the most a value can say: PQ's 10000 nits, HLG's scene
    private static double SceneLight(int transfer, double v) => transfer switch
    {
        16 => GainLight(16, v) * 203 / 10000,
        18 => v <= 0.5 ? v * v / 3 : (Math.Exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12,
        _ => GainLight(transfer, v),
    };

    private static double SceneStored(int transfer, double light) => light <= 0 ? 0 : transfer switch
    {
        16 => GainStored(16, light * 10000 / 203),
        18 => light <= 1.0 / 12 ? Math.Sqrt(3 * light) : 0.17883277 * Math.Log(12 * light - 0.28466892) + 0.55991073,
        _ => GainStored(transfer, light),
    };

    /// <summary>BT.2100's matrices and those of IPT-C2, and what undoes one.</summary>
    private static double[] LmsOfRgb(int matrix) => matrix == 15 ? new[] { 1747 / 4096.0, 2169 / 4096.0, 180 / 4096.0, 673 / 4096.0, 3029 / 4096.0, 394 / 4096.0, 50 / 4096.0, 207 / 4096.0, 3839 / 4096.0 }
        : new[] { 1688 / 4096.0, 2146 / 4096.0, 262 / 4096.0, 683 / 4096.0, 2951 / 4096.0, 462 / 4096.0, 99 / 4096.0, 309 / 4096.0, 3688 / 4096.0 };

    private static double[] IctcpOfLms(int matrix, int transfer) => (matrix == 15 ? new[] { 1638, 1638, 820, 18248, -19870, 1622, 3300, 1463, -4763.0 } : transfer == 18 ? new[] { 2048, 2048, 0, 3625, -7465, 3840, 9500, -9212, -288.0 } : new[] { 2048, 2048, 0, 6610, -13613, 7003, 17933, -17390, -543.0 })
        .Select(x => x / 4096).ToArray();

    /// <summary>m * x = v, by Cramer's rule.</summary>
    private static double[] Solve(double[] m, double[] v)
    {
        static double Det(double[] a) => a[0] * (a[4] * a[8] - a[5] * a[7]) - a[1] * (a[3] * a[8] - a[5] * a[6]) + a[2] * (a[3] * a[7] - a[4] * a[6]);
        var x = new double[3];
        for (int c = 0; c < 3; c++)
        {
            var a = (double[])m.Clone();
            for (int r = 0; r < 3; r++) a[3 * r + c] = v[r];
            x[c] = Det(a) / Det(m);
        }
        return x;
    }

    private static double[] Product(double[] m, double[] v) => Enumerable.Range(0, 3).Select(r => m[3 * r] * v[0] + m[3 * r + 1] * v[1] + m[3 * r + 2] * v[2]).ToArray();

    /// <summary>The luma weights of constant luminance: BT.2020's, or those the primaries' chromaticities give (H.273, equations 39 to 44).</summary>
    private static (double Red, double Blue) ConstantWeights(int matrix, int primaries) => matrix == 10 ? (0.2627, 0.0593) : primaries switch
    {
        1 => (0.2126390058715103, 0.0721923153607337),
        9 => (0.2627002120112670, 0.0593017164698620),
        12 => (0.2289745640697488, 0.0792869140937450),
        _ => throw new ArgumentOutOfRangeException(nameof(primaries)),
    };

    /// <summary>Red, green and blue as they are stored (0 to 1), and how far an error of floats in the light may move each.</summary>
    private static (double[] Rgb, double[] Slack) CurvedTruth(int matrix, int primaries, int transfer, double y, double u, double v)
    {
        static double Within(double x) => Math.Clamp(x, 0, 1);
        if (matrix is 1 or 2 or 9)
        {
            var (wr, wb) = matrix switch { 1 => (0.2126, 0.0722), 9 => (0.2627, 0.0593), _ => (0.299, 0.114) };
            double red2 = y + 2 * (1 - wr) * v, blue2 = y + 2 * (1 - wb) * u;
            return (new[] { Within(red2), Within((y - wr * red2 - wb * blue2) / (1 - wr - wb)), Within(blue2) }, new[] { 5e-7, 5e-7, 5e-7 });
        }
        if (matrix == 11) return (new[] { Within(2 * v + 0.991902 * y), Within(y), Within((2 * u + y) / 0.986566) }, new[] { 5e-7, 5e-7, 5e-7 });
        const double floats = 4e-6;   // of the brightest light: a dark colour beside a bright one is the difference of large numbers
        static double Inside(double x) => Math.Clamp(x, 0, 1);
        double Moved(double light, double error) => Inside(SceneStored(transfer, light + error)) - Inside(SceneStored(transfer, light - error));
        if (matrix is 14 or 15)
        {
            double[] lms = Solve(IctcpOfLms(matrix, transfer), new[] { y, u, v }).Select(x => SceneLight(transfer, Inside(x))).ToArray(), rgb = Solve(LmsOfRgb(matrix), lms);
            return (rgb.Select(x => Inside(SceneStored(transfer, x))).ToArray(), rgb.Select(x => Moved(x, floats * lms.Max())).ToArray());
        }
        var (kr, kb) = ConstantWeights(matrix, primaries);
        double b = Inside(y + 2 * u * (u <= 0 ? SceneStored(transfer, 1 - kb) : 1 - SceneStored(transfer, kb)));
        double r = Inside(y + 2 * v * (v <= 0 ? SceneStored(transfer, 1 - kr) : 1 - SceneStored(transfer, kr)));
        double luminance = SceneLight(transfer, Inside(y)), red = SceneLight(transfer, r), blue = SceneLight(transfer, b), green = (luminance - kr * red - kb * blue) / (1 - kr - kb);
        return (new[] { r, Inside(SceneStored(transfer, green)), b }, new[] { 0, Moved(green, floats * Math.Max(luminance, Math.Max(red, blue))), 0 });
    }

    /// <summary>Compare a picture with the truth for its planes; says how far off the values are beyond what floats explain, or what is wrong.</summary>
    private static (double Furthest, string? Wrong) CurvedDifference(byte[] planes, Av1PictureFormat f, bool full, int matrix, int primaries, int transfer, byte[] got, PixelFormat format, double[]? alpha, bool premultiplied)
    {
        int d = f.BitDepth, w = f.Width, h = f.Height, cw = f.ChromaWidth, ch = f.ChromaHeight, max = format == PixelFormat.Rgba16 ? 65535 : 255;
        int Sample(int at) => d > 8 ? planes[2 * at] | planes[2 * at + 1] << 8 : planes[at];
        double black = full ? 0 : 16 << d - 8, luma = full ? (1 << d) - 1 : 219 << d - 8, chroma = full ? (1 << d) - 1 : 224 << d - 8, furthest = 0;
        double Chroma(int plane, int x, int y)
        {
            // linear between the middles of the samples
            double sx = (x + 0.5) / (1 << f.SubsamplingX) - 0.5, sy = (y + 0.5) / (1 << f.SubsamplingY) - 0.5;
            int x0 = (int)Math.Floor(sx), y0 = (int)Math.Floor(sy);
            double At(int cx, int cy) => Sample(w * h + plane * cw * ch + Math.Clamp(cy, 0, ch - 1) * cw + Math.Clamp(cx, 0, cw - 1));
            double fx = sx - x0, fy = sy - y0;
            return (((At(x0, y0) * (1 - fx) + At(x0 + 1, y0) * fx) * (1 - fy) + (At(x0, y0 + 1) * (1 - fx) + At(x0 + 1, y0 + 1) * fx) * fy) - (1 << d - 1)) / chroma;
        }
        // (those with matrices 0, 8, 16 and 17 have a chroma sample for each pixel; their formulas are H.273's for the integers)
        (double[] Rgb, double[] Slack) Pixel(int x, int y)
        {
            int i = y * w + x, s = Sample(i), u = f.SubsamplingX != 0 ? 1 << d - 1 : Sample(w * h + i), v = f.SubsamplingX != 0 ? 1 << d - 1 : Sample(2 * w * h + i), middle = 1 << d - 1;
            double[] Parts(double r, double g, double b, double most) => new[] { Math.Clamp(r / most, 0, 1), Math.Clamp(g / most, 0, 1), Math.Clamp(b / most, 0, 1) };
            double[] rounding = { 5e-7, 5e-7, 5e-7 };
            if (f.Monochrome) return (Parts(s - black, s - black, s - black, luma), rounding);
            if (matrix == 0) return (Parts(v - black, s - black, u - black, luma), rounding);
            if (matrix == 8) return (Parts(s - black - (u - middle) + (v - middle), s - black + (u - middle), s - black - (u - middle) - (v - middle), luma), rounding);
            if (matrix is 16 or 17)
            {
                int cg = u - middle, co = v - middle, t = s - (cg >> 1), b = t - (co >> 1);
                return (Parts(b + co, t + cg, b, (1 << d - (matrix == 16 ? 2 : 1)) - 1), rounding);
            }
            return CurvedTruth(matrix, primaries, transfer, (s - black) / luma, Chroma(0, x, y), Chroma(1, x, y));
        }
        for (int y = 0; y < h; y++)
            for (int x = 0; x < w; x++)
            {
                int i = y * w + x;
                var (rgb, slack) = Pixel(x, y);
                double opaque = alpha == null ? 1 : Math.Round(Math.Clamp(alpha[i], 0, 1) * max, MidpointRounding.AwayFromZero) / max;
                for (int c = 0; c < 4; c++)
                {
                    int have = max == 255 ? got[4 * i + c] : got[8 * i + 2 * c] | got[8 * i + 2 * c + 1] << 8;
                    double want, more = 0;
                    if (c == 3) want = opaque * max;
                    else if (!premultiplied) (want, more) = (rgb[c] * max, slack[c] * max);
                    else if (opaque == 0) want = 0;
                    else (want, more) = (Math.Min(rgb[c] / opaque, 1) * max, (slack[c] + 0.5 / 65535) / opaque * max);   // (colours are rounded to 16 bits before alpha is divided out)
                    double off = Math.Abs(have - want) - more;
                    furthest = Math.Max(furthest, off);
                    if (off > 0.52) return (furthest, $"pixel ({x}, {y}) channel {c}: {have}, want {want:F3} (floats explain {more:F3})");
                }
            }
        return (furthest, null);
    }

    /// <summary>
    /// The kernel alone, over planes of every depth, chroma format and range, half of them real colours and half any values at all, with and without alpha: each value is the nearest to the exact
    /// one. One digest of all results holds that every backend writes the same.
    /// </summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_CurvedMatrices_EveryFormat()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            using var kernel = new AvifCurvedKernel(acc);
            await kernel.EnsureKernelsAsync();
            var failures = new List<string>();
            using var digest = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);
            using var digestOfMore = IncrementalHash.CreateHash(HashAlgorithmName.SHA256);   // (11 and 15 came later)
            var random = new Random(1014);
            const int w = 45, h = 27;
            double furthest = 0;
            int pictures = 0;
            foreach (var (matrix, primaries, transfer) in new[] { (10, 9, 14), (10, 9, 1), (13, 9, 14), (13, 12, 13), (13, 1, 1), (13, 9, 16), (14, 9, 16), (14, 9, 18), (11, 10, 16), (11, 10, 2), (15, 9, 16), (15, 9, 18) })
                foreach (int depth in new[] { 8, 10, 12 })
                    foreach (var (sx, sy) in new[] { (0, 0), (1, 0), (1, 1) })
                    {
                        bool full = pictures % 4 is 0 or 3;
                        int kind = pictures % 3;   // 0: no alpha, 1: straight, 2: multiplied
                        var format = pictures % 5 < 3 ? PixelFormat.Rgba16 : PixelFormat.Rgba8;
                        var picture = new Av1PictureFormat(w, h, sx, sy, depth, false, matrix, full, transfer) { ColorPrimaries = primaries };
                        int cw = picture.ChromaWidth, ch = picture.ChromaHeight, top = (1 << depth) - 1;
                        double lumaRange = full ? top : 219 << depth - 8, chromaRange = full ? top : 224 << depth - 8;
                        var values = new int[w * h + 2 * cw * ch];
                        for (int i = 0; i < values.Length; i++) values[i] = random.Next(top + 1);
                        for (int y = 0; y < h / 2; y++)
                            for (int x = 0; x < w; x++)
                            {
                                double[] rgb = { random.NextDouble(), random.NextDouble(), random.NextDouble() }, yuv;
                                if (x < 20) rgb = new[] { x / 19.0, x / 19.0, x / 19.0 };
                                if (matrix == 11) yuv = new[] { rgb[1], (0.986566 * rgb[2] - rgb[1]) / 2, (rgb[0] - 0.991902 * rgb[1]) / 2 };
                                else if (matrix is 14 or 15) yuv = Product(IctcpOfLms(matrix, transfer), Product(LmsOfRgb(matrix), rgb.Select(v => SceneLight(transfer, v)).ToArray()).Select(l => SceneStored(transfer, l)).ToArray());
                                else
                                {
                                    var (kr, kb) = ConstantWeights(matrix, primaries);
                                    double l = SceneStored(transfer, kr * SceneLight(transfer, rgb[0]) + (1 - kr - kb) * SceneLight(transfer, rgb[1]) + kb * SceneLight(transfer, rgb[2])), u = rgb[2] - l, v = rgb[0] - l;
                                    yuv = new[] { l, u / 2 / (u <= 0 ? SceneStored(transfer, 1 - kb) : 1 - SceneStored(transfer, kb)), v / 2 / (v <= 0 ? SceneStored(transfer, 1 - kr) : 1 - SceneStored(transfer, kr)) };
                                }
                                values[y * w + x] = Math.Clamp((int)Math.Round(yuv[0] * lumaRange) + (full ? 0 : 16 << depth - 8), 0, top);
                                int at = w * h + (y >> sy) * cw + (x >> sx);
                                values[at] = Math.Clamp((int)Math.Round(yuv[1] * chromaRange) + (1 << depth - 1), 0, top);
                                values[at + cw * ch] = Math.Clamp((int)Math.Round(yuv[2] * chromaRange) + (1 << depth - 1), 0, top);
                            }
                        byte[] planes = depth == 8 ? values.Select(v => (byte)v).ToArray() : values.SelectMany(v => new[] { (byte)v, (byte)(v >> 8) }).ToArray();
                        var opaque = Enumerable.Range(0, w * h).Select(i => (byte)(i % 9 == 0 ? 0 : i % 9 < 4 ? 255 : random.Next(256))).ToArray();
                        var alpha = kind == 0 ? (Av1PictureFormat?)null : new Av1PictureFormat(w, h, 1, 1, 8, true, 2, true);
                        string name = $"matrix {matrix}, primaries {primaries}, curve {transfer}, {depth} bits, 4:{(sx == 0 ? "4:4" : sy == 0 ? "2:2" : "2:0")}, {(full ? "full" : "limited")} range, alpha {kind}, {format}";
                        int size = w * h * ImageInfo.BytesPerPixel(format);
                        using var planesOn = DeviceVerify.Upload(acc, planes);
                        using var alphaOn = DeviceVerify.Upload(acc, opaque);
                        using var output = DeviceVerify.Poisoned(acc, size);
                        var arg = AvifPixelKernels.Arguments(picture, matrix, primaries, full, alpha, kind == 2, format) ?? throw new Exception(name + ": no conversion");
                        kernel.Convert(planesOn.View, alphaOn.View, output.View, arg, picture, full, matrix, primaries, transfer);
                        byte[] got = await DeviceTransfer.DownloadAsync(output.View, size);
                        (matrix is 11 or 15 ? digestOfMore : digest).AppendData(got);
                        var (off, wrong) = CurvedDifference(planes, picture, full, matrix, primaries, transfer, got, format, kind == 0 ? null : opaque.Select(a => a / 255.0).ToArray(), kind == 2);
                        furthest = Math.Max(furthest, off);
                        if (wrong != null) failures.Add($"{name}: {wrong}");
                        pictures++;
                    }
            string all = Convert.ToHexString(digest.GetHashAndReset()), more = Convert.ToHexString(digestOfMore.GetHashAndReset());
            Console.WriteLine($"[report] {acc.AcceleratorType}: constant luminance, ICtCp, IPT-C2 and Y'D'zD'x, {pictures} pictures, furthest from the exact value {furthest:F3}, digests {all[..16]} and {more[..16]}, {failures.Count} failures");
            if (all[..16] != "9D3E59B94A6C8215") failures.Add($"digest {all[..16]}: not the bits other backends write");
            if (more[..16] != "5ABC9B88A8BE11BF") failures.Add($"digest {more[..16]} for the matrices 11 and 15: not the bits other backends write");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Files whose colour box names such a matrix: grids, alpha, limited range; a curve that is not named; a matrix that is not known.</summary>
    [TestMethod(Timeout = 300000, Category = "NotOnWebGL")]
    public async Task AvifDecoderGpu_CurvedMatrices_InFiles()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, SerialStreamKernels);
        try
        {
            using var dec = new AvifDecoderGpu(acc);
            using var av1 = new Av1DecoderGpu(acc);
            var failures = new List<string>();
            var fixtures = AvifFixtures().ToDictionary(x => x.Name);
            byte[] With(string name, int primaries, int transfer, int matrix)
            {
                byte[] file = fixtures[name].File;
                int at = FindBytes(file, "colrnclx"u8) + 8;
                (file[at], file[at + 1], file[at + 2], file[at + 3], file[at + 4], file[at + 5]) = (0, (byte)primaries, 0, (byte)transfer, 0, (byte)matrix);
                return file;
            }
            int read = 0;
            foreach (string name in new[] { "matrix9_9_full_10", "matrix1_1_limited_8", "alpha10_limited", "alpha10_limited_premultiplied", "libavif_420_full" })
                foreach (var (primaries, transfer, matrix, curve) in new[] { (9, 14, 10, 14), (9, 2, 10, 14), (12, 13, 13, 13), (12, 2, 13, 13), (9, 16, 14, 16), (9, 2, 14, 16), (9, 18, 14, 18), (10, 16, 11, 16), (9, 16, 15, 16), (9, 2, 15, 16) })
                    try
                    {
                        var x = fixtures[name];
                        byte[] file = With(name, primaries, transfer, matrix);
                        var avif = AvifFile.Read(file);
                        av1.Reset();
                        var (picture, planesOn) = (await av1.DecodePacketOnDeviceAsync(avif.Data(avif.Primary!)))!.Value;
                        byte[] planes = await DeviceTransfer.DownloadAsync(planesOn, picture.PlanarBytes);
                        foreach (var format in new[] { PixelFormat.Rgba8, PixelFormat.Rgba16 })
                        {
                            // alpha has nothing to do with the matrix: that of the file as it was
                            byte[] before = (await dec.DecodeAsync(x.File, format)).Pixels, got = (await dec.DecodeAsync(file, format)).Pixels;
                            double[] alpha = Enumerable.Range(0, x.Width * x.Height).Select(i => format == PixelFormat.Rgba16 ? (before[8 * i + 6] | before[8 * i + 7] << 8) / 65535.0 : before[4 * i + 3] / 255.0).ToArray();
                            if (CurvedDifference(planes, picture, avif.Nclx!.Value.FullRange, matrix, primaries, curve, got, format, alpha, x.Premultiplied).Wrong is { } wrong)
                                failures.Add($"{name} with primaries {primaries}, curve {transfer}, matrix {matrix}, {format}: {wrong}");
                            read++;
                        }
                    }
                    catch (Exception e) { failures.Add($"{name}, matrix {matrix}: {Cause(e)}"); }

            foreach (int unknown in new[] { 3, 18 })
                await ThrowsAsync<NotSupportedException>(() => dec.DecodeAsync(With("matrix1_1_limited_8", 1, 1, unknown)), $"matrix {unknown}");
            await ThrowsAsync<NotSupportedException>(() => dec.DecodeAsync(With("matrix1_1_limited_8", 9, 3, 14)), "ICtCp with a curve that is not known");
            await ThrowsAsync<NotSupportedException>(() => dec.DecodeAsync(With("matrix1_1_limited_8", 3, 13, 13)), "constant luminance with primaries that are not known");
            Console.WriteLine($"[report] {acc.AcceleratorType}: files with constant luminance, ICtCp, IPT-C2 and Y'D'zD'x, {read} pictures, {failures.Count} failures");
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

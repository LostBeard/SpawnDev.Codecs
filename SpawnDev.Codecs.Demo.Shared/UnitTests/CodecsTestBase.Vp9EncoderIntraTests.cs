// The VP9 encoder's intra modes on key frames (Vp9IntraEncodeKernels.IntraWaveKernel, the symbols by Vp9BlockSymbols) and its
// transform sizes on every frame (Vp9EncodeCost). The modes: pictures with
// an edge direction for every mode, every kind of block at the picture's edges, fine to coarse quantizers, several tiles. A decoder
// must show what the encoder predicts the next frame from, both bool coders must write the same bytes, every mode must be used, and
// the pictures must cost less than with DC prediction alone: squared error + bits at what the encoder takes a bit to be worth.

using SpawnDev.Codecs.Video.Vp9;
using SpawnDev.Codecs.Video.Vp9.Decoder;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Fields of 32x32 pixels, each with waves of its own direction (the eight of VP9's directional modes), a slope in both directions or almost nothing;
    /// moved by <paramref name="n"/> pixels a frame.
    /// </summary>
    private static double Vp9DirectionTexture(double x, double y, int phase)
    {
        int field = (int)Math.Floor(x / 32) * 3 + (int)Math.Floor(y / 32) * 5 + phase;
        field = ((field % 10) + 10) % 10;
        if (field == 8) return 60 + 1.7 * (((x % 32) + 32) % 32) + 2.1 * (((y % 32) + 32) % 32);
        if (field == 9) return 128 + 3 * Math.Sin(x / 9 + y / 7);
        // the waves run along the edge direction: 90 (V), 180 (H), 45, 135, 117, 153, 207 and 63 degrees
        double angle = new[] { 90.0, 180, 45, 135, 116.6, 153.4, 206.6, 63.4 }[field] * Math.PI / 180;
        double across = x * Math.Sin(angle) + y * Math.Cos(angle);
        return 128 + 70 * Math.Sin(across * 2 * Math.PI / 11 + phase);
    }

    private static (byte[] Y, byte[] U, byte[] V) Vp9DirectionFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) y[r * w + c] = (byte)Math.Clamp(Math.Round(Vp9DirectionTexture(c + n, r, 0)), 0, 255);
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                u[r * cw + c] = (byte)Math.Clamp(Math.Round(64 + Vp9DirectionTexture(2 * c + n, 2 * r, 0) / 2), 0, 255);
                v[r * cw + c] = (byte)Math.Clamp(Math.Round(192 - Vp9DirectionTexture(2 * c + n, 2 * r, 0) / 2), 0, 255);
            }
        return (y, u, v);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_IntraModes_DecoderAgreesAndFewerBytes()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            var used = new long[20];
            // the last one: two tile columns and two tile rows
            foreach (var (w, h, tiles) in new[] { (320, 320, 0), (144, 72, 0), (70, 50, 0), (200, 9, 0), (9, 200, 0), (16, 16, 0), (1, 1, 0), (520, 136, 1) })
                foreach (int q in new[] { 1, 40, 140, 255 })
                {
                    if (tiles != 0 && q != 40) continue;
                    string tag = $"{w}x{h} q{q}";
                    using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var plain = new Vp9EncoderGpu(acc) { IntraModes = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var dec = new Vp9DecoderGpu(acc);
                    for (int n = 0; n < 3; n++)
                    {
                        // key, inter, key again in the same sequence (the contexts and the mode info of the inter frame are behind it)
                        bool key = n != 1;
                        string f = $"{tag} frame {n}";
                        var (y, u, v) = Vp9DirectionFrame(w, h, 3 * n);
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q, key);
                        var (b, isKey) = await parallel.EncodeFrameAsync(y, u, v, w, h, q, key);
                        if (isKey != key) { failures.Add($"{f}: key frame {isKey}"); break; }
                        if (!a.AsSpan().SequenceEqual(b)) { failures.Add($"{f}: {b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); break; }
                        var recon = await parallel.ReadReconAsync();
                        Vp9VideoFrame? shown;
                        try { shown = await dec.DecodePacketAsync(b); }
                        catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); break; }
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) { failures.Add($"{f}: decoder != encoder reconstruction"); break; }
                        if (!key) continue;
                        var modes = await parallel.ReadIntraModesAsync();
                        for (int m = 0; m < modes.Length; m++) used[m] += modes[m];
                        if (n != 0) continue;
                        var (c, _) = await plain.EncodeFrameAsync(y, u, v, w, h, q);
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        long error = SquaredError(source, recon), plainError = SquaredError(source, await plain.ReadReconAsync());
                        report.Add($"{tag}: {b.Length} B, squared error {error}, DC alone {c.Length} B, {plainError}");
                        // measured on Velocity: 5.6 % (q1) to 17 % (q255) less
                        double step = Vp9Dequantizer.AcQuant(q, 0), worth = step * step / 8 / 64;
                        double cost = error + 8 * worth * b.Length, plainCost = plainError + 8 * worth * c.Length;
                        if (w == 320 && cost > plainCost * 0.96) failures.Add($"{tag}: cost {cost:0} ({b.Length} B, squared error {error}), DC alone {plainCost:0} ({c.Length} B, {plainError})");
                    }
                }
            string counts = $"luma modes {string.Join(' ', used.Take(10))}, chroma {string.Join(' ', used.Skip(10))}";
            Console.WriteLine($"[report] {acc.AcceleratorType}: {counts}; " + string.Join(" | ", report));
            if (used.Any(m => m == 0)) failures.Add($"a mode is never used: {counts}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>
    /// A picture that needs every transform size, in key and in inter frames: smooth slopes whose brightness changes from frame to frame, waves, and single dots at
    /// new places in every frame on a flat ground.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9MixedDetailFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        var random = new Random(977 + n);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                int part = (c / 48 + r / 48) % 3;
                double value = part == 0 ? 90 + 60 * Math.Sin((c + 2 * n) / 21.0) * Math.Cos((r - n) / 17.0) + 9 * n
                    : part == 1 ? 128 + 45 * Math.Sin((c + 3 * n) * 0.9 + Math.Sin(r * 0.6 + n)) * Math.Cos(r * 0.7)
                    : 100;
                y[r * w + c] = (byte)Math.Clamp(Math.Round(value), 0, 255);
            }
        for (int dot = 0; dot < w * h / 90; dot++)
        {
            int c = random.Next(w), r = random.Next(h);
            if ((c / 48 + r / 48) % 3 == 2) y[r * w + c] = (byte)(random.Next(2) * 200 + 20);
        }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                u[r * cw + c] = (byte)(128 + (y[Math.Min(2 * r, h - 1) * w + Math.Min(2 * c, w - 1)] - 128) / 4);
                v[r * cw + c] = (byte)(120 + 20 * Math.Sin((c + r + n) / 13.0));
            }
        return (y, u, v);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public async Task Vp9EncoderGpu_TransformSizes_DecoderAgreesAndCostsLess()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            var used = new long[8];
            const int frames = 5;
            foreach (var (w, h) in new[] { (288, 288), (144, 72), (70, 50), (200, 9), (9, 200) })
                foreach (int q in new[] { 1, 40, 120, 220 })
                {
                    string tag = $"{w}x{h} q{q}";
                    using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true };
                    using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false };
                    using var largest = new Vp9EncoderGpu(acc) { TransformSizes = false };
                    using var dec = new Vp9DecoderGpu(acc);
                    long bytes = 0, error = 0, largestBytes = 0, largestError = 0;
                    for (int n = 0; n < frames; n++)
                    {
                        string f = $"{tag} frame {n}";
                        var (y, u, v) = Vp9MixedDetailFrame(w, h, n);
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        var (b, key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        if (!a.AsSpan().SequenceEqual(b)) { failures.Add($"{f}: {b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); break; }
                        var recon = await parallel.ReadReconAsync();
                        Vp9VideoFrame? shown;
                        try { shown = await dec.DecodePacketAsync(b); }
                        catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); break; }
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) { failures.Add($"{f}: decoder != encoder reconstruction"); break; }
                        var sizes = await parallel.ReadTransformSizesAsync();
                        for (int m = 0; m < sizes.Length; m++) used[m] += sizes[m];
                        var (c, _) = await largest.EncodeFrameAsync(y, u, v, w, h, q);
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        bytes += b.Length;
                        error += SquaredError(source, recon);
                        largestBytes += c.Length;
                        largestError += SquaredError(source, await largest.ReadReconAsync());
                    }
                    // one number for both: error + bits * what the encoder takes a bit to be worth (AC step squared / 16, in the transforms' scale of 64)
                    double step = Vp9Dequantizer.AcQuant(q, 0), worth = step * step / 16 / 64;
                    double cost = error + 8 * worth * bytes, largestCost = largestError + 8 * worth * largestBytes;
                    report.Add($"{tag}: {bytes} B, squared error {error}, largest only {largestBytes} B, {largestError}, cost {100 * (cost / largestCost - 1):+0.0;-0.0} %");
                    if (w == 288 && cost > largestCost * 0.99) failures.Add($"{tag}: cost {cost:0}, with the largest transforms {largestCost:0}");
                }
            string counts = $"intra 4x4 / 8x8 / 16x16 {string.Join(' ', used.Take(3))}, inter {string.Join(' ', used.Skip(4).Take(3))}";
            Console.WriteLine($"[report] {acc.AcceleratorType}: {counts}; " + string.Join(" | ", report));
            if (used.Take(3).Concat(used.Skip(4).Take(3)).Any(m => m == 0)) failures.Add($"a transform size is never used: {counts}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

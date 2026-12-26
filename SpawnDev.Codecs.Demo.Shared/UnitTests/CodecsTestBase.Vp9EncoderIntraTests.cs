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
                    // measured on Velocity: -12.3, -21.1, -21.3, -0.7 % (-22.7, -37.7, -36.8, +0.2 % when blocks had fewer sizes: they now do a part of the work in
                    // both encoders, which take less than before)
                    if (w == 288 && cost > largestCost * (q == 220 ? 1.005 : q == 1 ? 0.9 : 0.82)) failures.Add($"{tag}: cost {cost:0}, with the largest transforms {largestCost:0}");
                }
            string counts = $"intra 4x4 / 8x8 / 16x16 {string.Join(' ', used.Take(3))}, inter {string.Join(' ', used.Skip(4).Take(3))}";
            Console.WriteLine($"[report] {acc.AcceleratorType}: {counts}; " + string.Join(" | ", report));
            if (used.Take(3).Concat(used.Skip(4).Take(3)).Any(m => m == 0)) failures.Add($"a transform size is never used: {counts}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    /// <summary>Squares and discs of a few pixels to 40, each moving its own way over a still, softly striped ground: blocks at their edges need two vectors.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9MovingShapesFrame(int w, int h, int n) => Vp9ShapesFrame(w, h, n, 2500);

    /// <param name="area">Pixels of picture for each shape.</param>
    private static (byte[] Y, byte[] U, byte[] V) Vp9ShapesFrame(int w, int h, int n, int area)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) y[r * w + c] = (byte)Math.Round(110 + 30 * Math.Sin(c / 5.0 + r / 9.0) + 12 * Math.Sin(r / 3.0));
        Array.Fill(u, (byte)120);
        Array.Fill(v, (byte)135);
        var random = new Random(4711);
        for (int k = 0; k < 3 + w * h / area; k++)
        {
            int size = 6 + random.Next(35), x0 = random.Next(w), y0 = random.Next(h), dx = random.Next(-5, 6), dy = random.Next(-5, 6), shade = random.Next(30, 226), tint = random.Next(-50, 51);
            bool disc = random.Next(2) == 0;
            int left = x0 + dx * n, top = y0 + dy * n;
            for (int r = Math.Max(0, top); r < Math.Min(h, top + size); r++)
                for (int c = Math.Max(0, left); c < Math.Min(w, left + size); c++)
                {
                    int ox = 2 * (c - left) - size, oy = 2 * (r - top) - size;
                    if (disc && ox * ox + oy * oy > size * size) continue;
                    y[r * w + c] = (byte)Math.Clamp(shade + 18 * Math.Sin((c - left) * 1.1) * Math.Cos((r - top) * 0.8), 0, 255);
                    u[(r / 2) * cw + c / 2] = (byte)(128 + tint);
                    v[(r / 2) * cw + c / 2] = (byte)(128 - tint / 2);
                }
        }
        return (y, u, v);
    }

    /// <summary>
    /// Few such shapes, and in the left half a brightness that changes slowly over the picture and from frame to frame: still areas without a coefficient, and wide smooth
    /// differences for the largest transforms.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9ChangingLightFrame(int w, int h, int n)
    {
        var (y, u, v) = Vp9ShapesFrame(w, h, n, 12000);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w / 2; c++) y[r * w + c] = (byte)Math.Clamp(y[r * w + c] + 14 * Math.Sin(c / 33.0 + r / 41.0 + 0.9 * n), 0, 255);
        return (y, u, v);
    }

    /// <summary>The moving shapes, and in every frame a few patches with smooth pictures nobody has seen before: nothing in the frame before predicts them.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9NewPatchesFrame(int w, int h, int n)
    {
        var (y, u, v) = Vp9MovingShapesFrame(w, h, n);
        int cw = (w + 1) / 2;
        var random = new Random(900 + n);
        for (int k = 0; k < 1 + w * h / 9000; k++)
        {
            int wide = Math.Min(w, 24 + random.Next(40)), high = Math.Min(h, 24 + random.Next(40)), left = random.Next(w - wide + 1), top = random.Next(h - high + 1);
            double across = random.NextDouble() * 5 - 2.5, down = random.NextDouble() * 5 - 2.5;
            int shade = random.Next(60, 196), tint = random.Next(-60, 61);
            for (int r = top; r < top + high; r++)
                for (int c = left; c < left + wide; c++)
                {
                    y[r * w + c] = (byte)Math.Clamp(shade + across * (c - left - wide / 2) + down * (r - top - high / 2), 0, 255);
                    u[(r / 2) * cw + c / 2] = (byte)(128 + tint);
                    v[(r / 2) * cw + c / 2] = (byte)(128 - tint);
                }
        }
        return (y, u, v);
    }

    /// <summary>
    /// Everything moves by parts of a pixel: on the left fine clean stripes, which the sharp filter keeps, on the right a soft picture under noise that is new in every frame,
    /// where the smooth one leaves less of the last frame's.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9PartPixelFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        var grain = new Random(7100 + n);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double x0 = c - 0.37 * n, y0 = r + 0.61 * n;
                double value = c < w / 2
                    ? 128 + 45 * Math.Sin(x0 * 1.7 + 0.3 * Math.Sin(y0 / 11)) + 35 * Math.Sin(y0 * 1.1 + x0 * 0.4)
                    : Vp9SmoothTexture(c - 1.63 * n, r + 0.81 * n, 5) + grain.Next(-7, 8);
                y[r * w + c] = (byte)Math.Clamp(Math.Round(value), 0, 255);
            }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                u[r * cw + c] = (byte)Math.Clamp(Math.Round(128 + 30 * Math.Sin((c - 0.4 * n) / 6.0)), 0, 255);
                v[r * cw + c] = (byte)Math.Clamp(Math.Round(128 + 30 * Math.Sin((r + 0.4 * n) / 7.0)), 0, 255);
            }
        return (y, u, v);
    }

    /// <summary>
    /// Motions in eighths of a pixel: on the left fine clean stripes, at the top right a soft picture; below that one that is slow and faster than 8 pixels a frame by turns, so
    /// that the vectors around it, and those of the frame before, now allow eighths and now do not.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9EighthsFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        var y = new byte[w * h]; var u = new byte[cw * ch]; var v = new byte[cw * ch];
        double turns = 11.125 * ((n + 1) / 2) + 0.375 * (n / 2);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double x0 = c - 0.375 * n, y0 = r + 0.625 * n;
                double value = c < w / 2 ? 128 + 45 * Math.Sin(x0 * 1.7 + 0.3 * Math.Sin(y0 / 11)) + 35 * Math.Sin(y0 * 1.1 + x0 * 0.4)
                    : r < h / 2 ? Vp9SmoothTexture(c + 1.125 * n, r - 0.875 * n, 5)
                    : Vp9SmoothTexture(c - turns, r - 0.125 * n, 9);
                y[r * w + c] = (byte)Math.Clamp(Math.Round(value), 0, 255);
            }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                double dx = c < cw / 2 ? 0.375 * n : r < ch / 2 ? -1.125 * n : turns, dy = c < cw / 2 ? -0.625 * n : r < ch / 2 ? 0.875 * n : 0.125 * n;
                u[r * cw + c] = (byte)Math.Clamp(Math.Round(128 + 30 * Math.Sin((c - dx / 2) / 6.0)), 0, 255);
                v[r * cw + c] = (byte)Math.Clamp(Math.Round(128 + 30 * Math.Sin((r - dy / 2) / 7.0)), 0, 255);
            }
        return (y, u, v);
    }

    /// <summary>
    /// A decoder reads the last bit of a vector only where the vector it predicts is short, so one with eighths of a pixel in the wrong place becomes another one, and the picture
    /// is not the encoder's. Where they are possible they are only taken where that costs less, so the limit is that they never cost more (not measured yet).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_HighPrecisionVectors_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("eighths of a pixel in vectors", Vp9EighthsFrame, e => e.HighPrecisionVectors = false, Array.Empty<int>(), keyFrames: false, limit: 1, eighths: true);

    /// <summary>
    /// The filters save what the residual would otherwise have to say: most in the middle. Measured on Velocity at 288x288: -0.03 % (q20: nearly all bits are residual either way),
    /// -4.6 % (q80), -1.1 % (q160), so the limit is only that they never cost more.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_Filters_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("interpolation filters", Vp9PartPixelFrame, e => e.SwitchableFilters = false, Array.Empty<int>(), keyFrames: false, limit: 1, filters: true);

    /// <summary>
    /// Three pictures that take turns, their shapes moving on: the fourth frame's picture was last seen in the key frame (alt-ref by then), the fifth's in the third frame (golden).
    /// A frame that comes back should cost little, so most of the cost is the other two inter frames'. Measured on Velocity at 288x288: -21.5 % (q20), -19.9 % (q80), -15.9 % (q160).
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_GoldenReferences_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("golden and alt-ref references", Vp9TakingTurnsFrame, e => e.GoldenReferences = false, Array.Empty<int>(), keyFrames: false, limit: 0.85, olderReferences: true,
            setup: e => e.GoldenInterval = 2);

    private static (byte[] Y, byte[] U, byte[] V) Vp9TakingTurnsFrame(int w, int h, int n)
    {
        int picture = new[] { 0, 1, 2, 0, 2 }[n % 5];
        var (y, u, v) = Vp9ShapesFrame(w, h, n + 40 * picture, 2500);
        if (picture == 1)
        {
            // upside down, the ground too: a decoder that takes the wrong frame shows it everywhere
            Array.Reverse(y);
            Array.Reverse(u);
            Array.Reverse(v);
        }
        if (picture == 2)
            for (int i = 0; i < y.Length; i++) y[i] = (byte)(255 - y[i]);
        return (y, u, v);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_IntraBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("intra blocks in inter frames", Vp9NewPatchesFrame, e => e.IntraBlocks = false, Array.Empty<int>(), keyFrames: false, limit: 0.97, intraBlocks: true);

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_SmallBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("8x8 blocks", Vp9MovingShapesFrame, e => e.SmallBlocks = false, new[] { 3 }, keyFrames: true, limit: 0.99);

    /// <summary>Parts of an 8x8 block with vectors or intra modes of their own. The limit is an expectation, not measured.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_TinyBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("4x4, 4x8 and 8x4 blocks", Vp9MovingTilesFrame, e => e.TinyBlocks = false, new[] { 0, 1, 2 }, keyFrames: true, limit: 1);

    /// <summary>Tiles of 12x12 pixels, each with a texture that moves in its own direction: every other edge and every fourth corner lies in the middle of 8x8 blocks.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9MovingTilesFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        byte[] y = new byte[w * h], u = new byte[cw * ch], v = new byte[cw * ch];
        // the texture's value at the luma pixel (x, row) and the tile's number
        (double Value, int Tile) At(int x, int row)
        {
            int tile = x / 12 + 5 * (row / 12), across = tile % 5 - 2, down = tile / 5 % 3 - 1;
            double ox = x - n * across + 31 * tile, oy = row - n * down + 17 * tile;
            return (Math.Sin(ox * 0.9 + oy * 0.35) * Math.Cos(oy * 0.8 - ox * 0.3), tile);
        }
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++) y[r * w + c] = (byte)Math.Round(128 + 60 * At(c, r).Value);
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                int tile = At(2 * c, 2 * r).Tile;
                u[r * cw + c] = (byte)(108 + tile % 7 * 6);
                v[r * cw + c] = (byte)(148 - tile % 6 * 7);
            }
        return (y, u, v);
    }

    /// <summary>Two intra modes for a 16x16 position, one in each half. The limit is an expectation, not measured.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_RectangularIntraBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("16x8 and 8x16 intra blocks", (w, h, n) => Vp9StripesFrame(w, h, n, 24), e => e.RectangularBlocks = false, new[] { 4, 5 }, keyFrames: true, limit: 1,
            interFrames: false);

    /// <summary>Intra blocks of 32x32 and 64x64 where an inter frame shows something new. The limit is an expectation, not measured.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_LargeIntraBlocksOfInterFrames_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x32 and 64x64 intra blocks", Vp9NewSkyFrame, e => e.LargeIntraBlocks = false, new[] { 9, 12 }, keyFrames: false, limit: 1, intraBlocks: true,
            onlyIntraSizes: true);

    /// <summary>Shapes that move over a still ground, and in every frame a soft slope of 136x136 pixels at another place that was not there before.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9NewSkyFrame(int w, int h, int n)
    {
        var (y, u, v) = Vp9ShapesFrame(w, h, n, 2500);
        int cw = (w + 1) / 2, left = n * 72 % 144, top = n * 40 % 120;
        for (int r = top; r < Math.Min(h, top + 136); r++)
            for (int c = left; c < Math.Min(w, left + 136); c++)
            {
                double along = Math.Cos(n) * (c - left) + Math.Sin(n) * (r - top);
                y[r * w + c] = (byte)Math.Clamp(Math.Round(40 + 38 * n + along * 0.4), 0, 255);
                u[r / 2 * cw + c / 2] = (byte)(90 + 15 * n);
                v[r / 2 * cw + c / 2] = (byte)(170 - 17 * n);
            }
        return (y, u, v);
    }

    /// <summary>Areas of 32x32 and 64x64 as two halves with an intra mode each. Measured on 2026-12-23 (Velocity, 288x288): 0.998, 0.996 and 0.994 of the cost without them.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_LargeRectangularIntraBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x16, 16x32, 64x32 and 32x64 intra blocks", (w, h, n) => Vp9StripesFrame(w, h, n, 48), e => e.RectangularBlocks = false, new[] { 7, 8, 10, 11 },
            keyFrames: true, limit: 1, interFrames: false);

    /// <summary>
    /// Stripes <paramref name="size"/> pixels wide, across in the left half and down in the right one, each of lines at an angle of its own: with 24 every other edge lies in the
    /// middle of 16x16 positions, with 48 in the middle of 32x32 areas.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9StripesFrame(int w, int h, int n, int size)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        byte[] y = new byte[w * h], u = new byte[cw * ch], v = new byte[cw * ch];
        int Stripe(int x, int row) => x < w / 2 ? row / size : 40 + x / size;
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                int stripe = Stripe(c, r);
                double angle = Math.PI / 8 * (stripe * 3 % 8), across = Math.Cos(angle) * c + Math.Sin(angle) * r + 2 * n;
                y[r * w + c] = (byte)Math.Round(128 + 55 * Math.Sin(across * 0.8 + stripe));
            }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                int stripe = Stripe(2 * c, 2 * r);
                u[r * cw + c] = (byte)(108 + stripe % 7 * 6);
                v[r * cw + c] = (byte)(148 - stripe % 6 * 7);
            }
        return (y, u, v);
    }

    /// <summary>What one 16x8 or 8x16 block says for two of 8x8. Measured on 2026-12-23 (Velocity, 288x288): 0.991, 0.972 and 0.975 of the cost without them at the three quantizers.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_RectangularBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("16x8 and 8x16 blocks", (w, h, n) => Vp9MovingBandsFrame(w, h, n, 24, 0), e => e.RectangularBlocks = false, new[] { 4, 5 }, keyFrames: false, limit: 0.995);

    /// <summary>
    /// Areas of 32x32 and 64x64 as two halves: edges between bands in the middle of both. The limit is an expectation, not measured: 16x16 blocks that take their neighbours' vectors
    /// cost little more.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_LargeRectangularBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x16, 16x32, 64x32 and 32x64 blocks", (w, h, n) => Vp9MovingBandsFrame(w, h, n, 48, 64), e => e.RectangularBlocks = false, new[] { 7, 8, 10, 11 },
            keyFrames: false, limit: 1);

    /// <summary>
    /// One vector for an area of 32x32 or 64x64 whose 16x16 positions each found another one: a picture that moves under fresh grain. The limit is an expectation, not measured.
    /// </summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_CommonVectors_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x32 and 64x64 blocks", Vp9GrainyPanFrame, e => e.LargeBlocks = false, new[] { 9, 12 }, keyFrames: false, limit: 1);

    /// <summary>Soft shapes that move by (3, 1) pixels a frame, and grain of up to 6 steps that is new in every frame.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9GrainyPanFrame(int w, int h, int n)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        byte[] y = new byte[w * h], u = new byte[cw * ch], v = new byte[cw * ch];
        var random = new Random(1000 + n);   // the same sequence in every run
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                double x = c - 3 * n, row = r - n;
                y[r * w + c] = (byte)Math.Round(128 + 30 * Math.Sin(x * 0.11 + 2 * Math.Sin(row * 0.05)) * Math.Cos(row * 0.09) + random.Next(-6, 7));
            }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                double x = c - 1.5 * n, row = r - 0.5 * n;
                u[r * cw + c] = (byte)Math.Round(128 + 12 * Math.Sin(x * 0.08) + random.Next(-2, 3));
                v[r * cw + c] = (byte)Math.Round(128 + 12 * Math.Cos(row * 0.07) + random.Next(-2, 3));
            }
        return (y, u, v);
    }

    /// <summary>
    /// Bands <paramref name="size"/> pixels wide, rows in the left half and columns in the right one, each moving along itself in its own direction, the first one
    /// <paramref name="before"/> pixels outside the picture. 24 and 0: every other edge between two bands lies in the middle of 16x16 positions. 48 and 64: edges at 32, 80, 176 and 224,
    /// in the middle of areas of 64x64, 32x32, 32x32 and 64x64.
    /// </summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9MovingBandsFrame(int w, int h, int n, int size, int before)
    {
        int cw = (w + 1) / 2, ch = (h + 1) / 2;
        byte[] y = new byte[w * h], u = new byte[cw * ch], v = new byte[cw * ch];
        // where the luma pixel (x, y) was in the first frame, and its band
        (double X, double Y, int Band) Origin(int x, int row)
        {
            bool rows = x < w / 32 * 16;
            int band = ((rows ? row : x) + before) / size, moves = n * (band % 2 == 0 ? 1 + band % 3 : -1 - band % 3);
            return rows ? (x - moves, row, band) : (x, row - moves, band + 40);
        }
        double Wave(double x, double row, int band, double fine) =>
            Math.Sin((x * 0.9 + row * 0.3) * fine + band * 1.7) * Math.Cos((row * 0.8 - x * 0.25) * fine + band * 0.9) + 0.6 * Math.Sin((x + 2 * row) * 0.31 * fine + band * 2.3);
        for (int r = 0; r < h; r++)
            for (int c = 0; c < w; c++)
            {
                var (ox, oy, band) = Origin(c, r);
                y[r * w + c] = (byte)Math.Clamp(Math.Round(128 + 55 * Wave(ox, oy, band, 0.6)), 0, 255);
            }
        for (int r = 0; r < ch; r++)
            for (int c = 0; c < cw; c++)
            {
                var (ox, oy, band) = Origin(2 * c, 2 * r);
                u[r * cw + c] = (byte)Math.Clamp(Math.Round(128 + 25 * Wave(ox, oy, band, 0.2)), 0, 255);
                v[r * cw + c] = (byte)Math.Clamp(Math.Round(128 - 25 * Wave(oy, ox, band, 0.2)), 0, 255);
            }
        return (y, u, v);
    }

    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_LargeBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x32 and 64x64 blocks", Vp9ChangingLightFrame, e => e.LargeBlocks = false, new[] { 9, 12 }, keyFrames: false, limit: 1.002);
    // Velocity, 288x288 at q 20 / 80 / 160: +0.1, -0.3, -1.2 %. All there is to save here is the syntax of still 16x16 blocks, which costs next to nothing once the
    // probabilities know them; what large blocks give on real clips is the bench's question

    /// <summary>The key frames alone: the inter frames after them predict from other pixels then. The limit is an expectation, not measured.</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_LargeIntraBlocks_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("32x32 and 64x64 intra blocks", Vp9SkyFrame, e => e.LargeIntraBlocks = false, new[] { 9, 12 }, keyFrames: true, limit: 0.99, interFrames: false);

    /// <summary>The still shapes' ground, and over it two thirds of sky: a flat part, and one whose light changes over more than a block.</summary>
    private static (byte[] Y, byte[] U, byte[] V) Vp9SkyFrame(int w, int h, int n)
    {
        var (y, u, v) = Vp9ShapesFrame(w, h, n, 12000);
        int cw = (w + 1) / 2, sky = h * 2 / 3;
        for (int r = 0; r < sky; r++)
            for (int c = 0; c < w; c++)
            {
                double light = c < w / 3 ? 0 : 24 * Math.Sin((c - w / 3) / 23.0) * Math.Cos(r / 19.0);
                y[r * w + c] = (byte)Math.Round(150 + light);
                u[(r / 2) * cw + c / 2] = 140;
                v[(r / 2) * cw + c / 2] = 118;
            }
        return (y, u, v);
    }

    /// <summary>The header changes a probability only where that saves bits, so no frame may get larger. (What a decoder makes of the changes: also the adaptation test.)</summary>
    [TestMethod(Timeout = 1800000, Category = "NotOnWebGL,GiantShader")]
    public Task Vp9EncoderGpu_ForwardUpdates_DecoderAgreesAndCostsLess() =>
        Vp9BlockChoiceTestAsync("probabilities in the headers", Vp9MovingShapesFrame, e => e.ForwardUpdates = false, Array.Empty<int>(), keyFrames: true, limit: 1.005);   // (other prices make other choices: +0.3 % at the coarsest quantizer, on every backend)

    /// <summary>
    /// Clips coded with a choice of the encoder and without it (<paramref name="without"/>): a decoder shows the encoder's reconstruction, both bool coders write the same
    /// bytes, blocks of every one of <paramref name="sizes"/> are used, and the choice makes the frames cost less, by the encoder's own measure.
    /// </summary>
    private async Task Vp9BlockChoiceTestAsync(string name, Func<int, int, int, (byte[] Y, byte[] U, byte[] V)> picture, Action<Vp9EncoderGpu> without, int[] sizes, bool keyFrames, double limit,
        bool intraBlocks = false, bool filters = false, bool olderReferences = false, Action<Vp9EncoderGpu>? setup = null, bool interFrames = true,
        bool eighths = false, bool onlyIntraSizes = false)
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        RequireFeatures(acc, AtomicKernels);
        try
        {
            var failures = new List<string>();
            var report = new List<string>();
            var used = new long[2, sizes.Length];   // of key frames, of inter frames
            var largest = new long[2];   // intra blocks of key frames and inter blocks with 32x32 transforms
            int kinds = interFrames ? 2 : 1;
            var filtered = new long[3];   // inter blocks with the regular, smooth and sharp filter
            var referenced = new long[4];   // blocks of inter frames: intra, from LAST, GOLDEN, ALTREF
            long intra = 0, positions = 0;   // of inter frames: 16x16 positions with intra blocks, all of them
            long fine = 0, fineNew = 0;   // of inter frames: blocks whose vector has eighths of a pixel, those that code it
            const int frames = 5;
            // sizes with every kind of block at the right and bottom edges; the last one with two tile columns and two tile rows
            foreach (var (w, h, tiles) in new[] { (288, 288, 0), (144, 72, 0), (72, 64, 0), (70, 50, 0), (200, 9, 0), (9, 200, 0), (520, 136, 1) })
                foreach (int q in new[] { 20, 80, 160 })
                {
                    if (tiles != 0 && q != 80) continue;
                    string tag = $"{w}x{h} q{q}";
                    using var serial = new Vp9EncoderGpu(acc) { SerialEntropy = true, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var parallel = new Vp9EncoderGpu(acc) { SerialEntropy = false, TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    using var whole = new Vp9EncoderGpu(acc) { TileColumnsLog2 = tiles, TileRowsLog2 = tiles };
                    without(whole);
                    foreach (var e in new[] { serial, parallel, whole }) setup?.Invoke(e);
                    using var dec = new Vp9DecoderGpu(acc);
                    double step = Vp9Dequantizer.AcQuant(q, 0);
                    var bytes = new long[2]; var error = new long[2]; var wholeBytes = new long[2]; var wholeError = new long[2];   // key, inter
                    for (int n = 0; n < frames; n++)
                    {
                        string f = $"{tag} frame {n}";
                        var (y, u, v) = picture(w, h, n);
                        var (a, _) = await serial.EncodeFrameAsync(y, u, v, w, h, q);
                        var (b, key) = await parallel.EncodeFrameAsync(y, u, v, w, h, q);
                        if (!a.AsSpan().SequenceEqual(b)) { failures.Add($"{f}: {b.Length} bytes from the parallel coder, {a.Length} from the serial one, not the same"); break; }
                        var recon = await parallel.ReadReconAsync();
                        Vp9VideoFrame? shown;
                        try { shown = await dec.DecodePacketAsync(b); }
                        catch (Exception ex) { failures.Add($"{f}: the decoder threw {ex.GetType().Name}: {ex.Message}"); break; }
                        if (shown == null || !shown.Planes.AsSpan().SequenceEqual(recon)) { failures.Add($"{f}: decoder != encoder reconstruction"); break; }
                        int kind = key ? 0 : 1;
                        var blocks = await parallel.ReadBlockSizesAsync(onlyIntraSizes);
                        for (int k = 0; k < sizes.Length; k++) used[kind, k] += blocks[sizes[k]];
                        largest[kind] += (await parallel.ReadTransformSizesAsync())[key ? 3 : 7];
                        intra += parallel.LastIntraPositions;
                        if (!key) filtered = filtered.Zip(await parallel.ReadFiltersAsync(), (sum, k) => sum + k).ToArray();
                        if (!key) referenced = referenced.Zip(await parallel.ReadReferencesAsync(), (sum, k) => sum + k).ToArray();
                        if (!key)
                        {
                            var found = await parallel.ReadEighthsAsync();
                            fine += found.Blocks;
                            fineNew += found.New;
                            positions += (w + 15) / 16 * ((h + 15) / 16);
                        }
                        var (c, _) = await whole.EncodeFrameAsync(y, u, v, w, h, q);
                        byte[] source = y.Concat(u).Concat(v).ToArray();
                        bytes[kind] += b.Length;
                        error[kind] += SquaredError(source, recon);
                        wholeBytes[kind] += c.Length;
                        wholeError[kind] += SquaredError(source, await whole.ReadReconAsync());
                    }
                    for (int kind = keyFrames ? 0 : 1; kind < kinds; kind++)
                    {
                        double worth = step * step / (kind == 0 ? parallel.IntraLambdaDivisor : parallel.InterLambdaDivisor) / 64;   // as the encoder decides
                        double cost = error[kind] + 8 * worth * bytes[kind], wholeCost = wholeError[kind] + 8 * worth * wholeBytes[kind];
                        report.Add($"{tag} {(kind == 0 ? "key" : "inter")}: {bytes[kind]} B, squared error {error[kind]}, without {wholeBytes[kind]} B, {wholeError[kind]}, cost {100 * (cost / wholeCost - 1):+0.0;-0.0} %");
                        if (w == 288 && cost > wholeCost * limit) failures.Add($"{tag} {(kind == 0 ? "key" : "inter")}: cost {cost:0}, without {name} {wholeCost:0}");
                    }
                }
            string Counts(int kind) => string.Join(" / ", Enumerable.Range(0, sizes.Length).Select(k => used[kind, k]));
            string counts = $"{name}: {Counts(0)} in key frames, {Counts(1)} in inter frames, {largest[0]} intra blocks of key frames and {largest[1]} inter blocks with 32x32 transforms, intra blocks at {intra} of the inter frames' {positions} positions, filters regular / smooth / sharp {string.Join(" / ", filtered)}, blocks intra / from LAST / GOLDEN / ALTREF {string.Join(" / ", referenced)}, {fine} with eighths in their vectors, {fineNew} of them NEWMV";
            Console.WriteLine($"[report] {acc.AcceleratorType}: {counts}; " + string.Join(" | ", report));
            for (int kind = keyFrames ? 0 : 1; kind < kinds; kind++)
                for (int k = 0; k < sizes.Length; k++)
                    if ((interFrames ? used[kind, k] : used[0, k] + used[1, k]) == 0) failures.Add($"a block size is never used: {counts}");   // (without inter costs to judge: in either kind)
            if (olderReferences && (referenced[2] == 0 || referenced[3] == 0)) failures.Add($"a reference is never used: {counts}");
            if (filters && filtered.Any(k => k == 0)) failures.Add($"a filter is never used: {counts}");
            if (eighths && (fineNew == 0 || fine == fineNew)) failures.Add($"no vector with eighths of a pixel is coded, or none is predicted: {counts}");
            if (intraBlocks && intra == 0) failures.Add($"no inter frame has an intra block: {counts}");
            if (sizes.Contains(9) && largest[keyFrames ? 0 : 1] == 0) failures.Add($"32x32 transforms are never used: {counts}");
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures.Take(12)));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

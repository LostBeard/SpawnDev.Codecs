// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The AV1 encoder's typed forward transform (Av1ForwardTypedGpu, all sixteen types) and the decoder's inverse (Av1Itx.Inverse2d),
// which the encoder's intra blocks of other types than DCT_DCT use, against the encoder's DCT_DCT pair that the decoders already agree
// with: for DCT_DCT the typed forward must give the same coefficients as Av1Forward2dTransformGpu, and the decoder's inverse the same
// residual as Av1Inverse2dTransformGpu (column-major there), at 4x4, 8x8 and 16x16. So the coefficient layouts are one, and an ADST
// block's coefficients mean to the decoder what the encoder meant. Then every other type must invert its own forward transform up to
// rounding, and so must every type in the blocks that are twice as high as wide, or as wide as high.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video.Av1;
using SpawnDev.Codecs.Video.Av1.Decoder;
using SpawnDev.ILGPU;
using SpawnDev.UnitTesting;
using static SpawnDev.Codecs.Demo.Shared.UnitTests.TestHelpers;

namespace SpawnDev.Codecs.Demo.Shared.UnitTests;

public abstract partial class CodecsTestBase
{
    /// <summary>
    /// Thread b = one block (size x size residual shorts at b * 256): [0] the typed forward of (type) to out at b * 2048, [256] the
    /// encoder's DCT_DCT forward, [512] the encoder's DCT_DCT inverse of the dequantized coefficients dq (at b * 256, row-major), [768]
    /// the decoder's inverse of the same in type (column-major residual), [1024 ..] scratch.
    /// </summary>
    private static void Av1TypedTransformProbeKernel(Index1D b, ArrayView<short> input, ArrayView<int> dq, ArrayView<int> outs, ArrayView<int> tab, int size, int type)
    {
        int n = size * size, o = b * 2048;
        var inView = input.SubView(b * 256, 256);
        Av1ForwardTypedGpu.Forward2d(inView, outs, o, o + 1024, o + 1600, size, size, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type]);
        if (size == 4) Av1Forward2dTransformGpu.Forward4x4DctDct(inView, 0, outs, o + 256, outs, o + 1024);
        else if (size == 8) Av1Forward2dTransformGpu.Forward8x8DctDct(inView, 0, outs, o + 256, outs, o + 1024);
        else Av1Forward2dTransformGpu.Forward16x16DctDct(inView, 0, outs, o + 256, outs, o + 1024);
        // the decoder's layout: coefficient (row r, column c) of the encoder's order at c * size + r
        for (int i = 0; i < n; i++) outs[o + 768 + (i % size) * size + i / size] = dq[b * 256 + i];
        if (size == 4) Av1Inverse2dTransformGpu.Inverse4x4DctDct(dq, b * 256, outs, o + 512, outs, o + 1024);
        else if (size == 8) Av1Inverse2dTransformGpu.Inverse8x8DctDct(dq, b * 256, outs, o + 512, outs, o + 1024);
        else Av1Inverse2dTransformGpu.Inverse16x16DctDct(dq, b * 256, outs, o + 512, outs, o + 1024);
        Av1Itx.Inverse2d(outs, o + 768, size == 16 ? 2 : size == 8 ? 1 : 0, size, size, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type], 8, outs, o + 1600, 16);
    }

    /// <summary>Thread b = one block (w x h residual shorts at b * 128): [0] its forward transform to out at b * 512, [128] the decoder's inverse of that (column-major), [256 ..] scratch.</summary>
    private static void Av1RectangleTransformProbeKernel(Index1D b, ArrayView<short> input, ArrayView<int> outs, ArrayView<int> tab, int w, int h, int type)
    {
        int o = b * 512;
        Av1ForwardTypedGpu.Forward2d(input.SubView(b * 128, 128), outs, o, o + 256, o + 384, w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type]);
        for (int i = 0; i < w * h; i++) outs[o + 128 + (i % w) * h + i / w] = outs[o + i];
        Av1Itx.Inverse2d(outs, o + 128, Av1LargeTransformKernels.TxOf(w, h), w, h, tab[Av1Tables.VtxTab + type], tab[Av1Tables.HtxTab + type], 8, outs, o + 256, 16);
    }

    /// <summary>
    /// The transforms of blocks twice as high as wide, or as wide as high: the decoder's inverse gives the residual back, and the coefficients have the scale of the squares': eight times
    /// the residual's own energy, which is what the quantizer and the prices of levels count with.
    /// </summary>
    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1TypedTransforms_OfRectangles_Invert()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, int, int, int>(Av1RectangleTransformProbeKernel);
            using var tab = acc.Allocate1D(Av1TableData.Data);
            const int blocks = 64;
            var rng = new Random(11);
            var failures = new List<string>();
            foreach (var (w, h) in new[] { (4, 8), (8, 4), (8, 16), (16, 8) })
            {
                var input = new short[blocks * 128];
                for (int b = 0; b < blocks; b++)
                    for (int i = 0; i < w * h; i++) input[b * 128 + i] = (short)(b == 0 ? 255 : b == 1 ? (i + i / w) % 2 * 510 - 255 : rng.Next(-255, 256));
                using var dIn = acc.Allocate1D(input);
                using var dOut = acc.Allocate1D<int>(blocks * 512);
                for (int type = 0; type < 16; type++)
                {
                    kernel(blocks, dIn.View, dOut.View, tab.View, w, h, type);
                    var outs = await dOut.CopyToHostAsync();
                    int worst = 0;
                    double least = double.MaxValue, most = 0;
                    for (int b = 0; b < blocks; b++)
                    {
                        double inside = 0, outside = 0;
                        for (int i = 0; i < w * h; i++)
                        {
                            worst = Math.Max(worst, Math.Abs(outs[b * 512 + 128 + i % w * h + i / w] - input[b * 128 + i]));
                            inside += (double)input[b * 128 + i] * input[b * 128 + i];
                            outside += (double)outs[b * 512 + i] * outs[b * 512 + i];
                        }
                        double scale = Math.Sqrt(outside / inside);
                        (least, most) = (Math.Min(least, scale), Math.Max(most, scale));
                    }
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {w}x{h} type {type}: the decoder's inverse of the forward is within {worst} of the residual, scale {least:F4} to {most:F4}");
                    if (worst > 2) failures.Add($"{w}x{h} type {type}: the decoder's inverse of the forward transform is off by up to {worst}");
                    if (least < 7.98 || most > 8.02) failures.Add($"{w}x{h} type {type}: a scale of {least:F4} to {most:F4} instead of 8");
                }
            }
            NoFailures(failures);
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }

    [TestMethod(Timeout = 600000, Category = "NotOnWebGL")]
    public async Task Av1TypedTransforms_MatchTheDctPairAndInvert()
    {
        var (ctx, acc) = await AcquireAcceleratorOrSkipAsync();
        try
        {
            var kernel = acc.LoadAutoGroupedStreamKernel<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<int>, ArrayView<int>, int, int>(Av1TypedTransformProbeKernel);
            using var tab = acc.Allocate1D(Av1TableData.Data);
            const int blocks = 64;
            var rng = new Random(7);
            var failures = new List<string>();
            foreach (int size in new[] { 4, 8, 16 })
            {
                int n = size * size;
                var input = new short[blocks * 256];
                var dq = new int[blocks * 256];
                for (int b = 0; b < blocks; b++)
                    for (int i = 0; i < n; i++)
                    {
                        input[b * 256 + i] = (short)rng.Next(-255, 256);
                        dq[b * 256 + i] = i < 12 || rng.Next(4) == 0 ? rng.Next(-2000, 2001) : 0;
                    }
                using var dIn = acc.Allocate1D(input);
                using var dDq = acc.Allocate1D(dq);
                using var dOut = acc.Allocate1D<int>(blocks * 2048);
                for (int type = 0; type < 16; type++)
                {
                    kernel(blocks, dIn.View, dDq.View, dOut.View, tab.View, size, type);
                    var outs = await dOut.CopyToHostAsync();
                    int mismatchF = 0, mismatchI = 0;
                    for (int b = 0; b < blocks; b++)
                    {
                        int o = b * 2048;
                        for (int i = 0; i < n && type == 0; i++)
                            if (outs[o + i] != outs[o + 256 + i]) mismatchF++;
                        for (int r = 0; r < size && type == 0; r++)
                            for (int c = 0; c < size; c++)
                                if (outs[o + 512 + r * size + c] != outs[o + 768 + c * size + r]) mismatchI++;
                    }
                    if (mismatchF > 0) failures.Add($"{size}x{size}: the typed DCT_DCT forward differs from the encoder's in {mismatchF} coefficients");
                    if (mismatchI > 0) failures.Add($"{size}x{size}: the decoder's DCT_DCT inverse differs from the encoder's in {mismatchI} samples");
                    if (type == 0) continue;
                    // the type inverts its own forward: forward the residual, the decoder's inverse of those coefficients
                    // (no quantizer: dq = the coefficients), against the residual
                    var coefs = new int[blocks * 256];
                    for (int b = 0; b < blocks; b++)
                        for (int i = 0; i < n; i++) coefs[b * 256 + i] = outs[b * 2048 + i];
                    using var dCoefs = acc.Allocate1D(coefs);
                    kernel(blocks, dIn.View, dCoefs.View, dOut.View, tab.View, size, type);
                    var back = await dOut.CopyToHostAsync();
                    int worst = 0;
                    for (int b = 0; b < blocks; b++)
                        for (int r = 0; r < size; r++)
                            for (int c = 0; c < size; c++)
                                worst = Math.Max(worst, Math.Abs(back[b * 2048 + 768 + c * size + r] - input[b * 256 + r * size + c]));
                    Console.WriteLine($"[report] {acc.AcceleratorType}: {size}x{size} type {type}: the decoder's inverse of the forward is within {worst} of the residual");
                    if (worst > 2) failures.Add($"{size}x{size} type {type}: the decoder's inverse of the forward transform is off by up to {worst}");
                }
            }
            True(failures.Count == 0, $"{failures.Count} failures:\n" + string.Join("\n", failures));
        }
        finally { ReleaseAccelerator(ctx, acc); }
    }
}

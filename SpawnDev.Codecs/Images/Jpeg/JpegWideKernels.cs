// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The end of the JPEG decoder for samples that need more than 8 bits: 12-bit files, lossless files (2 to 16 bits; those with
// 8 bits and fewer as well) and 8-bit files decoded with 12 bits (JpegDecodeOptions.HighPrecision).
//
//   IdctWide  (1 thread / block) dequantize + the ISLOW inverse DCT as libjpeg-turbo builds it for 12-bit samples: one bit less
//                                between the passes, 12-bit range limit. An 8-bit file's coefficients are multiplied by 16.
//   ColorWide (1 thread / pixel) upsampling, the lossless files' point transform, colour conversion at the file's precision, and
//                                the scaling to 8 or 16 bits, rounded to the nearest value (0 stays 0, the largest the largest).

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Loads and launches the kernels for samples of more than 8 bits.</summary>
internal sealed class JpegWideKernels
{
    private Action<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>> _idct = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<byte>, int> _color = null!;

    private readonly Accelerator _accelerator;
    private Task? _kernelsLoad;

    public JpegWideKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load the kernels once.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        await KernelLoadBatch.TogetherAsync(a,
            async () => _idct = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>>(IdctWideKernel),
            async () => _color = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<short>, ArrayView<int>, ArrayView<byte>, int>(ColorWideKernel));
    }

    /// <summary>Dequantize + inverse DCT of every block into 16-bit planes.</summary>
    public void Idct(ArrayView<short> coef, ArrayView<short> planes, ArrayView<int> meta, int totalBlocks) => _idct(totalBlocks, coef, planes, meta);

    /// <summary>Upsample + colour convert 16-bit planes to RGBA.</summary>
    public void ColorConvert(ArrayView<short> planes, ArrayView<int> meta, ArrayView<byte> output, int width, int pixelCount) => _color(pixelCount, planes, meta, output, width);

    /// <summary>Column <paramref name="c"/> of the block at <paramref name="co"/>, dequantized and transformed.</summary>
    private static JpegKernels.Idct8 Column(ArrayView<short> coef, ArrayView<int> meta, int co, int qo, int scale, int c)
        => JpegKernels.Idct1D(
            coef[co + c] * meta[qo + c] * scale, coef[co + 8 + c] * meta[qo + 8 + c] * scale,
            coef[co + 16 + c] * meta[qo + 16 + c] * scale, coef[co + 24 + c] * meta[qo + 24 + c] * scale,
            coef[co + 32 + c] * meta[qo + 32 + c] * scale, coef[co + 40 + c] * meta[qo + 40 + c] * scale,
            coef[co + 48 + c] * meta[qo + 48 + c] * scale, coef[co + 56 + c] * meta[qo + 56 + c] * scale, 12);

    /// <summary>libjpeg's post-IDCT range limit for 12 bits: clamp(v + 2048, 0, 4095) with the table's wrap-around at 16384.</summary>
    private static short RangeLimit12(int v)
    {
        int i = v & 16383;
        int r = i - 14336;
        if (i < 14336) r = 0;
        if (i < 8192) r = 4095;
        if (i < 2048) r = i + 2048;
        return (short)r;
    }

    private static void IdctWideKernel(Index1D index, ArrayView<short> coef, ArrayView<short> planes, ArrayView<int> meta)
    {
        int b = index.X;
        int nc = meta[JpegMeta.NumComps];
        int ci = 0;
        for (int c = 1; c < nc; c++)
        {
            if (b >= meta[JpegMeta.CompLayout + c * JpegMeta.CompLayoutStride + JpegMeta.ClBlockPrefix]) ci = c;
        }
        int cb = JpegMeta.CompLayout + ci * JpegMeta.CompLayoutStride;
        int local = b - meta[cb + JpegMeta.ClBlockPrefix];
        int perLine = meta[cb + JpegMeta.ClBlocksPerLine];
        int row = local / perLine;
        int col = local - row * perLine;
        int co = meta[cb + JpegMeta.ClCoefOffset] + local * 64;
        int qo = JpegMeta.Quant + ci * 64;
        int scale = meta[JpegMeta.CoefScale];

        var w0 = Column(coef, meta, co, qo, scale, 0);
        var w1 = Column(coef, meta, co, qo, scale, 1);
        var w2 = Column(coef, meta, co, qo, scale, 2);
        var w3 = Column(coef, meta, co, qo, scale, 3);
        var w4 = Column(coef, meta, co, qo, scale, 4);
        var w5 = Column(coef, meta, co, qo, scale, 5);
        var w6 = Column(coef, meta, co, qo, scale, 6);
        var w7 = Column(coef, meta, co, qo, scale, 7);

        int stride = meta[cb + JpegMeta.ClPlaneStride];
        int dst = meta[cb + JpegMeta.ClPlaneOffset] + (row * 8) * stride + col * 8;
        for (int r = 0; r < 8; r++)
        {
            var o = JpegKernels.Idct1D(JpegKernels.Pick(w0, r), JpegKernels.Pick(w1, r), JpegKernels.Pick(w2, r), JpegKernels.Pick(w3, r),
                JpegKernels.Pick(w4, r), JpegKernels.Pick(w5, r), JpegKernels.Pick(w6, r), JpegKernels.Pick(w7, r), 17);
            int d = dst + r * stride;
            planes[d] = RangeLimit12(o.V0);
            planes[d + 1] = RangeLimit12(o.V1);
            planes[d + 2] = RangeLimit12(o.V2);
            planes[d + 3] = RangeLimit12(o.V3);
            planes[d + 4] = RangeLimit12(o.V4);
            planes[d + 5] = RangeLimit12(o.V5);
            planes[d + 6] = RangeLimit12(o.V6);
            planes[d + 7] = RangeLimit12(o.V7);
        }
    }

    /// <summary>
    /// Component sample at output pixel (<paramref name="x"/>, <paramref name="y"/>) after libjpeg's upsampling. The triangle filters
    /// are written as one here: 3 parts of the nearest sample and 1 of the next one in each direction that is halved (at the border the
    /// nearest again), with libjpeg's alternating rounding. A lossless file's planes are never filtered (UpReplicate).
    /// </summary>
    private static int Sample(ArrayView<short> planes, ArrayView<int> meta, int comp, int x, int y)
    {
        int cb = JpegMeta.CompLayout + comp * JpegMeta.CompLayoutStride;
        int plane = meta[cb + JpegMeta.ClPlaneOffset];
        int stride = meta[cb + JpegMeta.ClPlaneStride];
        int mode = meta[cb + JpegMeta.ClUpMode];
        int sx = x / meta[cb + JpegMeta.ClHr];
        int sy = y / meta[cb + JpegMeta.ClVr];
        int v = planes[plane + sy * stride + sx] & 0xFFFF;
        bool halfX = (mode == JpegMeta.UpH2V1) | (mode == JpegMeta.UpH2V2);
        bool halfY = (mode == JpegMeta.UpH1V2) | (mode == JpegMeta.UpH2V2);
        if (halfX | halfY)
        {
            int nx = sx;
            int ny = sy;
            if (halfX)
            {
                nx = sx + ((x & 1) == 0 ? -1 : 1);
                if (nx < 0) nx = 0;
                if (nx > meta[cb + JpegMeta.ClDownW] - 1) nx = meta[cb + JpegMeta.ClDownW] - 1;
            }
            if (halfY)
            {
                ny = sy + ((y & 1) == 0 ? -1 : 1);
                if (ny < 0) ny = 0;
                if (ny > meta[cb + JpegMeta.ClDownH] - 1) ny = meta[cb + JpegMeta.ClDownH] - 1;
            }
            if (halfX & halfY)
            {
                int near = v * 3 + (planes[plane + ny * stride + sx] & 0xFFFF);
                int next = (planes[plane + sy * stride + nx] & 0xFFFF) * 3 + (planes[plane + ny * stride + nx] & 0xFFFF);
                v = (near * 3 + next + ((x & 1) == 0 ? 8 : 7)) >> 4;
            }
            else
            {
                int next = planes[plane + ny * stride + nx] & 0xFFFF;
                int odd = halfX ? x & 1 : y & 1;
                v = (v * 3 + next + 1 + odd) >> 2;
            }
        }
        return v << meta[JpegMeta.Lossless + comp * JpegMeta.LosslessStride + JpegMeta.LlShift];
    }

    private static int Clamp(int v, int max)
    {
        int r = v;
        if (r < 0) r = 0;
        if (r > max) r = max;
        return r;
    }

    /// <summary>
    /// (a * x + b * y + half) >> 16 with 16-bit fixed point factors, exact for samples of 16 bits, where the products leave 32 bits: the
    /// upper and the lower 8 bits of the samples are multiplied apart, and the lower part's carry rounds down like the whole would.
    /// </summary>
    private static int Weigh(int a, int x, int b, int y)
    {
        int low = a * (x & 255) + b * (y & 255) + 32768;
        int high = a * (x >> 8) + b * (y >> 8);
        return (high + (low >> 8)) >> 8;
    }

    /// <summary>v * to / from, rounded to the nearest (v up to 65535: the product fits 32 unsigned bits).</summary>
    private static int Rescale(int v, int from, int to) => (int)(((uint)v * (uint)to + (uint)(from >> 1)) / (uint)from);

    private static void ColorWideKernel(Index1D index, ArrayView<short> planes, ArrayView<int> meta, ArrayView<byte> output, int width)
    {
        int i = index.X;
        int y = i / width;
        int x = i - y * width;
        int nc = meta[JpegMeta.NumComps];
        int cs = meta[JpegMeta.ColorSpace];
        int bits = meta[JpegMeta.PlanePrecision];
        int max = (1 << bits) - 1;

        int r = Clamp(Sample(planes, meta, 0, x, y), max);
        int g = r;
        int b = r;
        int k = 0;
        if (nc > 1)
        {
            g = Clamp(Sample(planes, meta, 1, x, y), max);
            b = Clamp(Sample(planes, meta, 2, x, y), max);
        }
        if (nc > 3) k = Clamp(Sample(planes, meta, 3, x, y), max);

        if ((cs == JpegMeta.ColorYcc) | (cs == JpegMeta.ColorYcck))
        {
            // jdcolor.c's factors, at the file's precision
            int luma = r;
            int cb = g - (1 << (bits - 1));
            int cr = b - (1 << (bits - 1));
            r = Clamp(luma + Weigh(91881, cr, 0, 0), max);
            g = Clamp(luma + Weigh(-22554, cb, -46802, cr), max);
            b = Clamp(luma + Weigh(116130, cb, 0, 0), max);
            if (cs == JpegMeta.ColorYcck)
            {
                r = max - r;
                g = max - g;
                b = max - b;
            }
        }
        if (nc > 3)
        {
            // Four components are inverted CMYK as in the 8-bit path: ink c = max - stored, and R = K - c * K / max.
            r = k - Rescale(max - r, max, k);
            g = k - Rescale(max - g, max, k);
            b = k - Rescale(max - b, max, k);
        }

        if (meta[JpegMeta.OutputFormat] == 1)
        {
            int a = 65535;
            if (meta[JpegMeta.NativeSamples] != 0)
            {
                a = max;
            }
            else
            {
                r = Rescale(r, max, 65535);
                g = Rescale(g, max, 65535);
                b = Rescale(b, max, 65535);
            }
            int o = i * 8;
            output[o] = (byte)r;
            output[o + 1] = (byte)(r >> 8);
            output[o + 2] = (byte)g;
            output[o + 3] = (byte)(g >> 8);
            output[o + 4] = (byte)b;
            output[o + 5] = (byte)(b >> 8);
            output[o + 6] = (byte)a;
            output[o + 7] = (byte)(a >> 8);
        }
        else
        {
            int o = i * 4;
            output[o] = (byte)Rescale(r, max, 255);
            output[o + 1] = (byte)Rescale(g, max, 255);
            output[o + 2] = (byte)Rescale(b, max, 255);
            output[o + 3] = 255;
        }
    }
}

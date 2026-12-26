// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// The first two stages of the JPEG encoder for everything JpegEncoderKernels' 8-bit YCbCr path does not do: input of 16 bits,
// files of 2 to 16 bits, RGB, CMYK and YCCK, every sampling factor, smoothing, four quantization tables. After libjpeg-turbo's
// jccolor.c, jcsample.c, jcprepct.c, jfdctint.c and jcdctmgr.c (IJG licence, see NOTICE.md): the files are the same byte for byte.
//
//   Prep  (1 thread / sample)  conversion to the file's colours and precision, smoothing, downsampling: planes of 16 bits.
//   Fdct  (1 thread / block)   forward DCT and quantization, coefficients in zigzag order as the entropy coders take them.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Images.Jpeg;

/// <summary>Loads and launches the encoder's kernels for deep, multi-coloured and freely sampled pictures.</summary>
internal sealed class JpegWideEncoderKernels
{
    private Action<Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>> _prep = null!;
    private Action<Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, ArrayView<int>> _fdct = null!;

    private readonly Accelerator _accelerator;
    private Task? _prepLoad, _fdctLoad;

    public JpegWideEncoderKernels(Accelerator accelerator) => _accelerator = accelerator;

    /// <summary>Load what a picture needs, once: a lossless one has no transform.</summary>
    public async Task EnsureKernelsAsync(bool transform)
    {
        static bool Again(Task? t) => t == null || t.IsFaulted || t.IsCanceled;
        var a = _accelerator;
        if (Again(_prepLoad))
            _prepLoad = KernelLoadBatch.RunAsync(a, async () => _prep = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<short>, ArrayView<int>>(PrepKernel));
        if (transform && Again(_fdctLoad))
            _fdctLoad = KernelLoadBatch.RunAsync(a, async () => _fdct = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<short>, ArrayView<short>, ArrayView<int>, ArrayView<int>>(FdctKernel));
        await _prepLoad!;
        if (transform) await _fdctLoad!;
    }

    /// <summary>Input pixels to component planes.</summary>
    public void Prep(ArrayView<byte> input, ArrayView<short> planes, ArrayView<int> meta, int samples) => _prep(samples, input, planes, meta);

    /// <summary>Forward DCT and quantization of every block.</summary>
    public void Fdct(ArrayView<short> planes, ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> consts, int blocks)
        => _fdct(blocks, planes, coefs, meta, consts);

    // =================================================================================================================
    // Colours and sampling
    // =================================================================================================================

    /// <summary>Channel <paramref name="ch"/> of input pixel <paramref name="pixel"/> in the file's precision.</summary>
    private static int Channel(ArrayView<byte> input, ArrayView<int> meta, int pixel, int ch)
    {
        int i = pixel * 4 + ch;
        int max = meta[JpegEncMeta.MaxSample];
        int full = meta[JpegEncMeta.InputMax];
        int v = 0;
        if (meta[JpegEncMeta.InputBytes] == 2) v = input[2 * i] | (input[2 * i + 1] << 8);
        else v = input[i];
        if (full != max) v = (int)(((uint)v * (uint)max + (uint)(full >> 1)) / (uint)full);      // (InputMax = MaxSample: the samples are the file's)
        if (v > max) v = max;
        return v;
    }

    /// <summary>
    /// The component's value at an input pixel, clamped to the picture. The factors of jccolor.c with 16 bits; its rounding term just below a half keeps
    /// Cb and Cr in range.
    /// </summary>
    private static int Component(ArrayView<byte> input, ArrayView<int> meta, int x, int y, int conversion, int channel)
    {
        int width = meta[JpegEncMeta.Width];
        int height = meta[JpegEncMeta.Height];
        int xx = x;
        int yy = y;
        if (xx < 0) xx = 0;
        if (yy < 0) yy = 0;
        if (xx > width - 1) xx = width - 1;
        if (yy > height - 1) yy = height - 1;
        int pixel = yy * width + xx;
        int v = 0;
        if (conversion == 0)
        {
            v = Channel(input, meta, pixel, channel);
        }
        else
        {
            int r = Channel(input, meta, pixel, 0);
            int g = Channel(input, meta, pixel, 1);
            int b = Channel(input, meta, pixel, 2);
            int max = meta[JpegEncMeta.MaxSample];
            if (meta[JpegEncMeta.InvertRgb] != 0)
            {
                r = max - r;
                g = max - g;
                b = max - b;
            }
            int middle = (((max + 1) >> 1) << 16) + 32767;
            if (conversion == 1) v = (int)((19595u * (uint)r + 38470u * (uint)g + 7471u * (uint)b + 32768u) >> 16);      // (has room for 16 bits, the others for 12)
            else if (conversion == 2) v = (-11059 * r - 21709 * g + 32768 * b + middle) >> 16;
            else v = (32768 * r - 27439 * g - 5329 * b + middle) >> 16;
        }
        return v;
    }

    private static void PrepKernel(Index1D index, ArrayView<byte> input, ArrayView<short> planes, ArrayView<int> meta)
    {
        int i = index.X;
        int nc = meta[JpegEncMeta.NumComps];
        int ci = 0;
        for (int c = 1; c < nc; c++)
        {
            if (i >= meta[JpegEncMeta.Comp + c * JpegEncMeta.CompStride + JpegEncMeta.CPlaneOffset]) ci = c;
        }
        int cb = JpegEncMeta.Comp + ci * JpegEncMeta.CompStride;
        int local = i - meta[cb + JpegEncMeta.CPlaneOffset];
        int stride = meta[cb + JpegEncMeta.CPlaneStride];
        int row = local / stride;
        int col = local - row * stride;
        int hf = meta[cb + JpegEncMeta.CHf];
        int vf = meta[cb + JpegEncMeta.CVf];
        int smooth = meta[JpegEncMeta.Smoothing];
        int conversion = meta[JpegEncMeta.Conversion + ci];

        // rows below the last group of rows that has some of the picture repeat its last one (jcprepct.c; a smoothed picture has no such rows)
        int last = meta[cb + JpegEncMeta.CDsRows] - 1;
        if (row > last) row = last;

        bool same = (hf == 1) & (vf == 1);
        bool square = (hf == 2) & (vf == 2);
        bool smoothed = (smooth > 0) & (same | square);
        int border = smoothed ? 1 : 0;
        // smoothing: the pixels of a sample against the ones around them, scaled by 65536; the corners count half as much as the edges of a 2x2 sample
        int inside = same ? 65536 - smooth * 512 : 16384 - smooth * 80;
        int around = same ? smooth * 64 : smooth * 16;
        int sum = 0;
        for (int dy = -border; dy < vf + border; dy++)
        {
            for (int dx = -border; dx < hf + border; dx++)
            {
                int weight = 1;
                if (smoothed)
                {
                    bool across = (dx >= 0) & (dx < hf);
                    bool down = (dy >= 0) & (dy < vf);
                    weight = around;
                    if (across & down) weight = inside;
                    else if (square & (across | down)) weight = 2 * around;
                }
                sum += weight * Component(input, meta, col * hf + dx, row * vf + dy, conversion, ci);
            }
        }
        int n = hf * vf;
        int value = sum;
        if (smoothed) value = (sum + 32768) >> 16;
        else if ((hf == 2) & (vf == 1)) value = (sum + (col & 1)) >> 1;        // the rounding alternates: 0, 1, 0, 1 ...
        else if (square) value = (sum + 1 + (col & 1)) >> 2;                   // 1, 2, 1, 2 ...
        else if (n > 1) value = (sum + (n >> 1)) / n;
        planes[i] = (short)value;
    }

    // =================================================================================================================
    // Forward DCT (jfdctint.c) and quantization
    // =================================================================================================================

    /// <summary>
    /// One pass over 8 values: <paramref name="up"/> bits of extra precision in the first pass (2 for 8-bit samples, 1 for 12), taken away again in the
    /// second, where <paramref name="up"/> is negative.
    /// </summary>
    private static JpegEncoderKernels.Fdct8 Pass(int d0, int d1, int d2, int d3, int d4, int d5, int d6, int d7, int up)
    {
        int tmp0 = d0 + d7;
        int tmp7 = d0 - d7;
        int tmp1 = d1 + d6;
        int tmp6 = d1 - d6;
        int tmp2 = d2 + d5;
        int tmp5 = d2 - d5;
        int tmp3 = d3 + d4;
        int tmp4 = d3 - d4;

        int tmp10 = tmp0 + tmp3;
        int tmp13 = tmp0 - tmp3;
        int tmp11 = tmp1 + tmp2;
        int tmp12 = tmp1 - tmp2;

        int shift = 13 - up;
        int half = 1 << (shift - 1);
        var o = new JpegEncoderKernels.Fdct8();
        if (up > 0)
        {
            o.V0 = (tmp10 + tmp11) << up;
            o.V4 = (tmp10 - tmp11) << up;
        }
        else
        {
            int down = -up;
            int r = (1 << down) >> 1;
            o.V0 = (tmp10 + tmp11 + r) >> down;
            o.V4 = (tmp10 - tmp11 + r) >> down;
        }
        int z1 = (tmp12 + tmp13) * 4433;
        o.V2 = (z1 + tmp13 * 6270 + half) >> shift;
        o.V6 = (z1 + tmp12 * -15137 + half) >> shift;

        z1 = tmp4 + tmp7;
        int z2 = tmp5 + tmp6;
        int z3 = tmp4 + tmp6;
        int z4 = tmp5 + tmp7;
        int z5 = (z3 + z4) * 9633;
        tmp4 *= 2446;
        tmp5 *= 16819;
        tmp6 *= 25172;
        tmp7 *= 12299;
        z1 *= -7373;
        z2 *= -20995;
        z3 = z3 * -16069 + z5;
        z4 = z4 * -3196 + z5;
        o.V7 = (tmp4 + z1 + z3 + half) >> shift;
        o.V5 = (tmp5 + z2 + z4 + half) >> shift;
        o.V3 = (tmp6 + z2 + z3 + half) >> shift;
        o.V1 = (tmp7 + z1 + z4 + half) >> shift;
        return o;
    }

    private static JpegEncoderKernels.Fdct8 Row(ArrayView<short> planes, int p, int center, int up)
        => Pass((planes[p] & 0xFFFF) - center, (planes[p + 1] & 0xFFFF) - center, (planes[p + 2] & 0xFFFF) - center, (planes[p + 3] & 0xFFFF) - center,
                (planes[p + 4] & 0xFFFF) - center, (planes[p + 5] & 0xFFFF) - center, (planes[p + 6] & 0xFFFF) - center, (planes[p + 7] & 0xFFFF) - center, up);

    private static void FdctKernel(Index1D index, ArrayView<short> planes, ArrayView<short> coefs, ArrayView<int> meta, ArrayView<int> consts)
    {
        int b = index.X;
        int nc = meta[JpegEncMeta.NumComps];
        int ci = 0;
        for (int c = 1; c < nc; c++)
        {
            if (b >= meta[JpegEncMeta.Comp + c * JpegEncMeta.CompStride + JpegEncMeta.CBlockPrefix]) ci = c;
        }
        int cb = JpegEncMeta.Comp + ci * JpegEncMeta.CompStride;
        int local = b - meta[cb + JpegEncMeta.CBlockPrefix];
        int wib = meta[cb + JpegEncMeta.CWidthInBlocks];
        int by = local / wib;
        int bx = local - by * wib;
        int stride = meta[cb + JpegEncMeta.CPlaneStride];
        int p = meta[cb + JpegEncMeta.CPlaneOffset] + by * 8 * stride + bx * 8;
        int quant = JpegEncMeta.KQuantAll + 64 * meta[cb + JpegEncMeta.CQuant];
        int max = meta[JpegEncMeta.MaxSample];
        int center = (max + 1) >> 1;
        int up = max > 255 ? 1 : 2;

        var r0 = Row(planes, p, center, up);
        var r1 = Row(planes, p + stride, center, up);
        var r2 = Row(planes, p + 2 * stride, center, up);
        var r3 = Row(planes, p + 3 * stride, center, up);
        var r4 = Row(planes, p + 4 * stride, center, up);
        var r5 = Row(planes, p + 5 * stride, center, up);
        var r6 = Row(planes, p + 6 * stride, center, up);
        var r7 = Row(planes, p + 7 * stride, center, up);

        int target = meta[cb + JpegEncMeta.CCoefOffset] + local * 64;
        for (int c = 0; c < 8; c++)
        {
            var o = Pass(JpegEncoderKernels.Pick(r0, c), JpegEncoderKernels.Pick(r1, c), JpegEncoderKernels.Pick(r2, c), JpegEncoderKernels.Pick(r3, c),
                JpegEncoderKernels.Pick(r4, c), JpegEncoderKernels.Pick(r5, c), JpegEncoderKernels.Pick(r6, c), JpegEncoderKernels.Pick(r7, c), -up);
            for (int r = 0; r < 8; r++)
            {
                int n = r * 8 + c;
                coefs[target + consts[JpegEncMeta.KUnZigzag + n]] = (short)JpegEncoderKernels.Quantize(JpegEncoderKernels.Pick(o, r), consts[quant + n]);
            }
        }
    }
}

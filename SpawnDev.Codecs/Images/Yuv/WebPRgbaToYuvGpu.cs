// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// RGBA8 -> YUV 4:2:0 (+ alpha plane) exactly as libwebp's lossy encoder imports a picture
// (libwebp 1.6.0 src/enc/picture_csp_enc.c ImportYUVAFromRGBA), followed by WebPCleanupTransparentArea
// (src/enc/picture_tools_enc.c, YUV path), which libwebp runs unless config->exact. This file has the default conversion; the one
// with noise (`preprocessing` 2) is in WebPRgbaToYuvGpu.Dither.cs, the sharp one (`use_sharp_yuv`) in WebPRgbaToYuvGpu.Sharp.cs.
//
//   Y = (16839 r + 33059 g + 6420 b + 2^15 + (16 << 16)) >> 16                         (VP8RGBToY, no clip)
//   U, V from the 2x2 block averaged in a gamma-linear space: GammaToLinear table (gamma 0.80, 12-bit) summed over the
//   four samples, back through the interpolated LinearToGamma table, then VP8RGBToU/V with YUV_HALF << 2 rounding and the
//   0..255 clip. A block whose alpha sum is neither 0 nor 4 * 255 is ALPHA-WEIGHTED (sum a_i * lin_i, times the
//   kInvAlpha[sum a] reciprocal, >> 17). An odd last column / row repeats the sample (libwebp's SUM2 / rgb_stride = 0
//   cases are exactly the 2x2 formula with the duplicated sample).
//   Cleanup: every 8x8 luma block that is partly transparent gets its alpha-0 luma replaced by the integer mean of its
//   visible luma (SmoothenBlock, also for the partial right / bottom blocks); a run of fully transparent whole 8x8 blocks
//   along a block row is flattened (Y 8x8, U/V 4x4) to the Y/U/V of the first block of the run.
//
// Kernels: one thread per chroma sample (writes its <= 4 luma, 1 U, 1 V and <= 4 alpha bytes). The cleanup is in gather
// form (every thread stores only its own output element, so it also runs where a thread may store only at its own slot,
// WebGL): one thread per 8x8 block packs its visible luma count and sum; one thread per whole block finds where its run of
// fully transparent blocks starts; then one thread per luma pixel and one per chroma sample write their own value (the
// block mean for a hidden pixel of a partly transparent block, the run's first-block value inside a run). Reads never race
// the writes: the means read only visible luma, which nothing writes, and a run's first block keeps its own value. The
// host uploads the constant tables once and dispatches; nothing returns to the host.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Yuv;

/// <summary>Converts RGBA8 on the accelerator to YUV 4:2:0 + alpha exactly like libwebp's lossy encoder input.</summary>
public sealed partial class WebPRgbaToYuvGpu : IDisposable
{
    // Table layout in one int buffer.
    private const int GammaToLinearBase = 0;       // 256 entries
    private const int LinearToGammaBase = 256;     // 33 entries (GAMMA_TAB_SIZE + 1)
    private const int InvAlphaBase = 289;          // 1021 entries
    private const int TableSize = 289 + 1021;

    private readonly MemoryBuffer1D<int, Stride1D.Dense> _tables;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int> _convert = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int> _blockStats = null!;
    private Action<Index1D, ArrayView<int>, ArrayView<int>, int, int> _runStarts = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int> _cleanupLuma = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int> _cleanupChroma = null!;
    private readonly Accelerator _accelerator;
    private readonly StageBuffer<int> _stats, _runs;
    // The kernels above load lazily (EnsureKernelsAsync, awaited loads): the constructor compiles nothing.
    private Task? _kernelsLoad;

    /// <summary>Upload the libwebp tables. Compiles nothing: await <see cref="EnsureKernelsAsync"/> before <see cref="Convert"/>.</summary>
    public WebPRgbaToYuvGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _tables = accelerator.Allocate1D<int>(TableSize);
        _tables.View.CopyFromCPU(BuildTables());
        _stats = new StageBuffer<int>(accelerator);
        _runs = new StageBuffer<int>(accelerator);
        _random = new StageBuffer<int>(accelerator);
        _sharpW = new StageBuffer<int>(accelerator);
        _sharpChroma = new StageBuffer<int>(accelerator);
        _sharpSums = new StageBuffer<int>(accelerator);
    }

    /// <summary>Load the kernels once (awaited loads: each compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled) _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, LoadKernelsAsync);
        return _kernelsLoad;
    }

    private async Task LoadKernelsAsync()
    {
        var a = _accelerator;
        // started together: the browser builds their pipelines side by side
        await KernelLoadBatch.TogetherAsync(a,
            async () => _convert = await a.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int, int>(ConvertKernel),
            async () => _blockStats = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int>(BlockStatsKernel),
            async () => _runStarts = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<int>, ArrayView<int>, int, int>(RunStartKernel),
            async () => _cleanupLuma = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, ArrayView<int>, int, int>(CleanupLumaKernel),
            async () => _cleanupChroma = await a.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<byte>, ArrayView<int>, int, int>(CleanupChromaKernel));
    }

    /// <summary>libwebp's InitGammaTables and kInvAlpha, computed exactly as the C source does (double pow, + .5 truncation).</summary>
    internal static int[] BuildTables()
    {
        var t = new int[TableSize];
        const double kGamma = 0.80;
        const int kGammaScale = (1 << 12) - 1;
        double scale = (double)(1 << 7) / kGammaScale;
        double norm = 1.0 / 255.0;
        for (int v = 0; v <= 255; v++)
            t[GammaToLinearBase + v] = (ushort)(Math.Pow(norm * v, kGamma) * kGammaScale + .5);
        for (int v = 0; v <= 32; v++)
            t[LinearToGammaBase + v] = (int)(255.0 * Math.Pow(scale * v, 1.0 / kGamma) + .5);
        t[InvAlphaBase] = 0;
        for (int a = 1; a <= 4 * 255; a++)
            t[InvAlphaBase + a] = (1 << 19) / a;
        return t;
    }

    /// <summary>Size of the U (or V) plane: ((width + 1) / 2) x ((height + 1) / 2).</summary>
    public static long ChromaPlaneSize(int width, int height) => (long)((width + 1) >> 1) * ((height + 1) >> 1);

    /// <summary>
    /// Queue the conversion of tightly packed RGBA8 (<paramref name="width"/> x <paramref name="height"/>) into tightly packed
    /// planes; synchronize before reading them. <paramref name="alpha"/> receives the alpha plane (width x height).
    /// </summary>
    /// <param name="cleanupTransparent">libwebp's default (<c>exact = false</c>): smooth / flatten fully transparent areas.</param>
    public void Convert(
        ArrayView<byte> rgba, int width, int height,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha,
        bool cleanupTransparent = true)
    {
        Check(rgba, width, height, yPlane, uPlane, vPlane, alpha);
        int cw = (width + 1) >> 1;
        _convert((int)ChromaPlaneSize(width, height), rgba, yPlane, uPlane, vPlane, alpha, _tables.View, width, height, cw);
        if (cleanupTransparent) Cleanup(width, height, yPlane, uPlane, vPlane, alpha);
    }

    /// <summary>
    /// The same with libwebp's two other conversions; loads what they need on first use, then queues like <see cref="Convert"/>
    /// (both need an accelerator whose threads may store anywhere: not WebGL).
    /// </summary>
    /// <param name="dithering">0 (none) to 1: how much noise replaces the rounding (WebPPictureARGBToYUVADithered).</param>
    /// <param name="sharp">The conversion that keeps thin coloured lines sharp (WebPPictureSharpARGBToYUVA), without noise; pictures
    /// under 4 pixels in one direction are converted as usual.</param>
    public async Task ConvertAsync(
        ArrayView<byte> rgba, int width, int height,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha,
        bool cleanupTransparent = true, float dithering = 0f, bool sharp = false)
    {
        Check(rgba, width, height, yPlane, uPlane, vPlane, alpha);
        await EnsureKernelsAsync();
        if (sharp && width >= SharpMinSize && height >= SharpMinSize) await ConvertSharpAsync(rgba, width, height, yPlane, uPlane, vPlane, alpha);
        else if (!sharp && dithering > 0f) await ConvertDitheredAsync(rgba, width, height, yPlane, uPlane, vPlane, alpha, dithering);
        else
        {
            Convert(rgba, width, height, yPlane, uPlane, vPlane, alpha, cleanupTransparent);
            return;
        }
        if (cleanupTransparent) Cleanup(width, height, yPlane, uPlane, vPlane, alpha);
    }

    private static void Check(ArrayView<byte> rgba, int width, int height,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        long pixels = (long)width * height;
        if (pixels > int.MaxValue / 4) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
        long chroma = ChromaPlaneSize(width, height);
        if (rgba.Length < pixels * 4) throw new ArgumentException("rgba too short.", nameof(rgba));
        if (yPlane.Length < pixels) throw new ArgumentException("yPlane too short.", nameof(yPlane));
        if (uPlane.Length < chroma) throw new ArgumentException("uPlane too short.", nameof(uPlane));
        if (vPlane.Length < chroma) throw new ArgumentException("vPlane too short.", nameof(vPlane));
        if (alpha.Length < pixels) throw new ArgumentException("alpha too short.", nameof(alpha));
    }

    /// <summary>WebPCleanupTransparentArea of the planes.</summary>
    private void Cleanup(int width, int height, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<byte> alpha)
    {
        int blocks = ((width + 7) >> 3) * ((height + 7) >> 3);
        var stats = _stats.EnsureQueued(blocks);
        var runs = _runs.EnsureQueued(blocks);
        _blockStats(blocks, alpha, yPlane, stats, width, height);
        _runStarts(blocks, stats, runs, width, height);
        _cleanupLuma(width * height, alpha, yPlane, stats, runs, width, height);
        _cleanupChroma((int)ChromaPlaneSize(width, height), uPlane, vPlane, runs, width, height);
    }

    // ------------------------------------------------------------------
    // Kernels
    // ------------------------------------------------------------------

    /// <summary>libwebp Interpolate + LinearToGamma(base, 0): a 4-sample linear sum (premultiplied by 4) back to gamma, U/V scale.</summary>
    private static int LinearToGamma(ArrayView<int> t, int v)
    {
        int tabPos = v >> 9;            // GAMMA_TAB_FIX + 2
        int x = v & 511;                // (kGammaTabScale << 2) - 1
        int v0 = t[LinearToGammaBase + tabPos];
        int v1 = t[LinearToGammaBase + tabPos + 1];
        int y = v1 * x + v0 * (512 - x);
        return (y + 64) >> 7;           // kGammaTabRounder, GAMMA_TAB_FIX
    }

    private static int ClipUV(int uv, int rounding)
    {
        int s = (uv + rounding + (128 << 18)) >> 18;   // YUV_FIX + 2
        bool inRange = (s & ~0xff) == 0;
        int clamped = s < 0 ? 0 : 255;
        return inRange ? s : clamped;
    }

    private static int Channel(ArrayView<int> t, int c00, int c01, int c10, int c11,
        int a00, int a01, int a10, int a11, int aSum, bool weighted)
    {
        int l00 = t[GammaToLinearBase + c00], l01 = t[GammaToLinearBase + c01];
        int l10 = t[GammaToLinearBase + c10], l11 = t[GammaToLinearBase + c11];
        int plain = l00 + l01 + l10 + l11;
        // DIVIDE_BY_ALPHA(sum, a) = (sum * kInvAlpha[a]) >> (kAlphaFix - 2); the product fits 32 unsigned bits (libwebp asserts it)
        long sum = (long)a00 * l00 + (long)a01 * l01 + (long)a10 * l10 + (long)a11 * l11;
        int inv = t[InvAlphaBase + aSum];
        int divided = (int)((ulong)(sum * inv) >> 17);
        return LinearToGamma(t, weighted ? divided : plain);
    }

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void ConvertKernel(
        Index1D index, ArrayView<byte> rgba, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane,
        ArrayView<byte> alpha, ArrayView<int> t, int width, int height, int cw)
    {
        int cx = index % cw;
        int cy = index / cw;
        int x0 = cx * 2, y0 = cy * 2;
        bool hasX1 = x0 + 1 < width;
        bool hasY1 = y0 + 1 < height;
        int i00 = y0 * width + x0;

        // Luma and alpha of the (up to) four pixels this block owns, rounded with YUV_HALF.
        WriteLumaAlpha(rgba, yPlane, alpha, i00 * 4, i00, 1 << 15);
        if (hasX1) WriteLumaAlpha(rgba, yPlane, alpha, (i00 + 1) * 4, i00 + 1, 1 << 15);
        if (hasY1) WriteLumaAlpha(rgba, yPlane, alpha, (i00 + width) * 4, i00 + width, 1 << 15);
        bool both = hasX1 & hasY1;
        if (both) WriteLumaAlpha(rgba, yPlane, alpha, (i00 + width + 1) * 4, i00 + width + 1, 1 << 15);

        WriteChroma(rgba, uPlane, vPlane, t, width, height, cx, cy, index, 1 << 17, 1 << 17);
    }

    /// <summary>U and V of the 2x2 block (<paramref name="cx"/>, <paramref name="cy"/>); an odd last column / row repeats its sample.</summary>
    private static void WriteChroma(ArrayView<byte> rgba, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<int> t,
        int width, int height, int cx, int cy, int index, int roundingU, int roundingV)
    {
        int x0 = cx * 2, y0 = cy * 2;
        int x1 = x0 + 1 < width ? x0 + 1 : x0;
        int y1 = y0 + 1 < height ? y0 + 1 : y0;
        int p00 = (y0 * width + x0) * 4, p01 = (y0 * width + x1) * 4;
        int p10 = (y1 * width + x0) * 4, p11 = (y1 * width + x1) * 4;

        int a00 = rgba[p00 + 3], a01 = rgba[p01 + 3], a10 = rgba[p10 + 3], a11 = rgba[p11 + 3];
        int aSum = a00 + a01 + a10 + a11;
        bool weighted = (aSum != 0) & (aSum != 4 * 255);

        int r = Channel(t, rgba[p00], rgba[p01], rgba[p10], rgba[p11], a00, a01, a10, a11, aSum, weighted);
        int g = Channel(t, rgba[p00 + 1], rgba[p01 + 1], rgba[p10 + 1], rgba[p11 + 1], a00, a01, a10, a11, aSum, weighted);
        int b = Channel(t, rgba[p00 + 2], rgba[p01 + 2], rgba[p10 + 2], rgba[p11 + 2], a00, a01, a10, a11, aSum, weighted);

        uPlane[index] = (byte)ClipUV(-9719 * r - 19081 * g + 28800 * b, roundingU);
        vPlane[index] = (byte)ClipUV(28800 * r - 24116 * g - 4684 * b, roundingV);
    }

    private static void WriteLumaAlpha(ArrayView<byte> rgba, ArrayView<byte> yPlane, ArrayView<byte> alpha, int p, int i, int rounding)
    {
        int luma = 16839 * rgba[p] + 33059 * rgba[p + 1] + 6420 * rgba[p + 2];
        yPlane[i] = (byte)((luma + rounding + (16 << 16)) >> 16);
        alpha[i] = rgba[p + 3];
    }

    /// <summary>
    /// One thread per 8x8 block (the right / bottom ones clipped to the picture): (visible luma sum &lt;&lt; 8) | visible
    /// count, and bit 7 set when the block is a WHOLE 8x8 block of a whole 8-row strip with no visible pixel (flattened).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void BlockStatsKernel(Index1D index, ArrayView<byte> alpha, ArrayView<byte> yPlane, ArrayView<int> stats, int width, int height)
    {
        int bw = (width + 7) >> 3;
        int bx = index % bw, by = index / bw;
        int x0 = bx * 8, y0 = by * 8;
        int w = width - x0 < 8 ? width - x0 : 8;
        int h = height - y0 < 8 ? height - y0 : 8;
        int sum = 0, count = 0;
        for (int y = 0; y < h; y++)
        {
            int row = (y0 + y) * width + x0;
            for (int x = 0; x < w; x++)
            {
                bool visible = alpha[row + x] != 0;
                if (visible)
                {
                    count = count + 1;
                    sum = sum + yPlane[row + x];
                }
            }
        }
        bool whole = (w == 8) & (h == 8);
        int flat = (whole & (count == 0)) ? 128 : 0;
        stats[index] = (sum << 8) | flat | count;
    }

    /// <summary>One thread per block: for a flattened block, the block index its run of flattened blocks starts at; else -1.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void RunStartKernel(Index1D index, ArrayView<int> stats, ArrayView<int> runs, int width, int height)
    {
        int bw = (width + 7) >> 3;
        int bx = index % bw;
        int start = -1;
        if ((stats[index] & 128) != 0)
        {
            start = index;
            for (int k = 1; k <= bx; k++)
            {
                bool flatBefore = (stats[index - k] & 128) != 0;
                if (!flatBefore) k = bx + 1;
                else start = index - k;
            }
        }
        runs[index] = start;
    }

    /// <summary>
    /// One thread per luma pixel: SmoothenBlock (a hidden pixel of a PARTLY transparent block takes the integer mean of the
    /// block's visible luma) and the flattening (a pixel of a flattened block takes the top-left luma of its run's first block).
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void CleanupLumaKernel(Index1D index, ArrayView<byte> alpha, ArrayView<byte> yPlane, ArrayView<int> stats, ArrayView<int> runs,
        int width, int height)
    {
        int bw = (width + 7) >> 3;
        int x = index % width, y = index / width;
        int b = (y >> 3) * bw + (x >> 3);
        int st = stats[b];
        int count = st & 127;
        int x0 = (x >> 3) * 8, y0 = (y >> 3) * 8;
        int w = width - x0 < 8 ? width - x0 : 8;
        int h = height - y0 < 8 ? height - y0 : 8;
        bool partly = (count > 0) & (count < w * h);
        int run = runs[b];
        if (run >= 0)
        {
            int rx = (run % bw) * 8;
            yPlane[index] = yPlane[y0 * width + rx];
        }
        else if (partly & (alpha[index] == 0)) yPlane[index] = (byte)((st >> 8) / count);
    }

    /// <summary>One thread per chroma sample: inside a flattened block, the U / V at its run's first block (x / 2, y / 2 of its top-left).</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void CleanupChromaKernel(Index1D index, ArrayView<byte> uPlane, ArrayView<byte> vPlane, ArrayView<int> runs, int width, int height)
    {
        int cw = (width + 1) >> 1;
        int bw = (width + 7) >> 3;
        int cx = index % cw, cy = index / cw;
        int b = (cy >> 2) * bw + (cx >> 2);
        int run = runs[b];
        if (run >= 0)
        {
            int src = (cy >> 2) * 4 * cw + (run % bw) * 4;
            uPlane[index] = uPlane[src];
            vPlane[index] = vPlane[src];
        }
    }

    /// <summary>Release the tables and the working buffers.</summary>
    public void Dispose()
    {
        _tables.Dispose();
        _stats.Dispose();
        _runs.Dispose();
        _random.Dispose(); _randomTable?.Dispose();
        _sharpW.Dispose(); _sharpChroma.Dispose(); _sharpSums.Dispose(); _sharpState?.Dispose(); _sharpTable?.Dispose();
    }
}

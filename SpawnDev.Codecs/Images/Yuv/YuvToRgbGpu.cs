// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// YUV planes in any chroma format (4:2:0, 4:2:2, 4:4:0, 4:4:4), with 8, 10 or 12 bits a sample, any of the usual matrices and either range, to float RGB: every value
// is the 16-bit one ComfyUI's LoadVideo gives (ffmpeg's swscale, bilinear), times 1 / 65535. Derived as a black box, without reading ComfyUI or FFmpeg:
// Docs/comfyui-loadvideo-yuv-to-rgb.md has the measurements and the rules.
//
// One thread per output pixel. The chroma taps per axis come from a 16.16 position (centred siting, edges clamped, nearest when a chroma axis has fewer than 4 samples;
// an axis with as many chroma as luma samples gives each its own), 14-bit weights across (the row result cut to 19 bits) and 12-bit weights down (chroma at 17 bits). From
// there on every bit depth is the same: luma and chroma count in 1 / 512 of an 8-bit step. The matrix sum needs more than 32 bits; Channel splits it so that every term
// fits an int (equal to the 64-bit form for every input). Measured for 8 bits against the plain 64-bit form (2026-11-12, 1080p, identical output): CUDA 0.046 vs 0.086 ms,
// Velocity and the CPU accelerator 2-4% faster, WebGPU equal (1.03-1.15 vs 1.06-1.14 ms, 20 conversions per submit).

using System.Runtime.CompilerServices;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;
using SpawnDev.ILGPU;

namespace SpawnDev.Codecs.Images.Yuv;

/// <summary>What <see cref="YuvToRgbGpu"/>'s kernels need to know of the picture and its matrix.</summary>
public struct YuvToRgbArg
{
    /// <summary>The picture's size, a chroma plane's size, the bits a sample.</summary>
    public int Width, Height, ChromaWidth, ChromaHeight, BitDepth;
    /// <summary>The chroma samples a pixel is apart from the next, across and down, in 1 / 65536.</summary>
    public int StepX, StepY;
    /// <summary>Black's luma, the steps from there to white, and a step of it in 1 / 2^14 of the output.</summary>
    public int Black, Range, LumaScale;
    /// <summary>What Cr adds to red, Cb and Cr to green, and Cb to blue, in 1 / 2^14.</summary>
    public int RV, GU, GV, BU;
    /// <summary>1: the planes are G, B and R.</summary>
    public int IsRgb;
}

/// <summary>
/// Converts YUV planes of any chroma format, bit depth, matrix and range on the accelerator to float RGB, as ComfyUI's LoadVideo does; planes of G, B and R to the values they
/// stand for.
/// </summary>
public sealed class YuvToRgbGpu
{
    /// <summary>Largest width or height (keeps every position product inside an int).</summary>
    public const int MaxDimension = 16384;

    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<byte>, ArrayView<float>, YuvToRgbArg, float> _from8 = null!, _from16 = null!;
    private Action<Index1D, ArrayView<byte>, ArrayView<int>, YuvToRgbArg>? _toInt;
    private Task? _kernelsLoad, _intLoad;

    /// <summary>A converter on <paramref name="accelerator"/>. Compiles nothing: await <see cref="EnsureKernelsAsync"/> before <see cref="Convert"/>.</summary>
    public YuvToRgbGpu(Accelerator accelerator) => _accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));

    /// <summary>Load the kernels once (awaited loads: the compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, () => KernelLoadBatch.TogetherAsync(_accelerator,
                async () => _from8 = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<float>, YuvToRgbArg, float>(From8BitsKernel),
                async () => _from16 = await _accelerator.LoadAutoGroupedStreamKernelAsync<Index1D, ArrayView<byte>, ArrayView<float>, YuvToRgbArg, float>(From16BitsKernel)));
        return _kernelsLoad;
    }

    /// <summary>Load <see cref="ConvertToUInt16"/>'s kernel once.</summary>
    internal Task EnsureUInt16KernelAsync()
    {
        if (_intLoad == null || _intLoad.IsFaulted || _intLoad.IsCanceled)
            _intLoad = KernelLoadBatch.RunAsync(_accelerator, async () => _toInt = await _accelerator.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<byte>, ArrayView<int>, YuvToRgbArg>(ToUInt16Kernel));
        return _intLoad;
    }

    /// <summary>Bytes of a tight picture: Y (<paramref name="width"/> x <paramref name="height"/>), then U, then V; above 8 bits two bytes a sample.</summary>
    public static long PlanarBytes(int width, int height, ChromaSampling chroma, int bitDepth)
    {
        var (luma, each) = RgbToYuvGpu.PlaneBytes(width, height, chroma, bitDepth);
        return luma + 2 * each;
    }

    /// <summary>
    /// Queue the conversion of a tight picture (<see cref="PlanarBytes"/>: Y, U, V one after the other, above 8 bits 16-bit little endian: what <c>Vp9DecoderGpu</c> and
    /// <c>Av1DecoderGpu</c> write) to float RGB, interleaved (H x W x 3, ComfyUI's IMAGE layout for one frame). Synchronize before reading <paramref name="rgb"/>. One view for
    /// the three planes, so WebGPU binds them once (three views of one buffer can share a 4-byte word on tiny pictures, which its no-aliasing rule rejects).
    /// </summary>
    /// <param name="planes">The picture.</param>
    /// <param name="width">Its width.</param>
    /// <param name="height">Its height.</param>
    /// <param name="chroma">Its chroma format.</param>
    /// <param name="bitDepth">8, 10 or 12.</param>
    /// <param name="matrixCoefficients">H.273's matrix code: 1 BT.709, 4 FCC, 5 or 6 BT.601, 7 SMPTE 240M, 9 BT.2020, 2 unspecified (BT.601, as swscale takes it); 0: the planes are G, B
    /// and R (4:4:4 only), each value divided by the largest, so that saving <c>x * 255</c> without its fraction gives an 8-bit plane's bytes again.</param>
    /// <param name="fullRange">Black is 0 and white the largest value, not 16 and 235 (times 4 or 16).</param>
    /// <param name="rgb">width x height x 3 floats.</param>
    public void Convert(ArrayView<byte> planes, int width, int height, ChromaSampling chroma, int bitDepth, int matrixCoefficients, bool fullRange, ArrayView<float> rgb)
    {
        var arg = Arguments(planes.Length, width, height, chroma, bitDepth, matrixCoefficients, fullRange, rgb.Length);
        // a 16-bit value as ComfyUI has it: times float32(1 / 65535)
        (bitDepth > 8 ? _from16 : _from8)(width * height, planes, rgb, arg, arg.IsRgb != 0 ? 1f / arg.Range : 1f / 65535f);
    }

    /// <summary>As <see cref="Convert"/> for a picture with 8 bits, writing the 16-bit values (0 .. 65535) as ints.</summary>
    internal void ConvertToUInt16(ArrayView<byte> planes, int width, int height, ChromaSampling chroma, int matrixCoefficients, bool fullRange, ArrayView<int> rgb)
        => (_toInt ?? throw new InvalidOperationException("Await EnsureUInt16KernelAsync first."))(width * height, planes, rgb,
            Arguments(planes.Length, width, height, chroma, 8, matrixCoefficients, fullRange, rgb.Length));

    private static YuvToRgbArg Arguments(long bytes, int width, int height, ChromaSampling chroma, int bitDepth, int matrixCoefficients, bool fullRange, long values)
    {
        if (width is <= 0 or > MaxDimension) throw new ArgumentOutOfRangeException(nameof(width));
        if (height is <= 0 or > MaxDimension) throw new ArgumentOutOfRangeException(nameof(height));
        if (chroma is < ChromaSampling.Yuv420 or > ChromaSampling.Yuv444) throw new ArgumentOutOfRangeException(nameof(chroma));
        var arg = Matrix(matrixCoefficients, fullRange, bitDepth);
        if (matrixCoefficients == 0 && chroma != ChromaSampling.Yuv444) throw new ArgumentException("Planes of G, B and R are 4:4:4.", nameof(chroma));
        if (bytes < PlanarBytes(width, height, chroma, bitDepth)) throw new ArgumentException("planes must hold PlanarBytes(width, height, chroma, bitDepth).", "planes");
        if (values < (long)width * height * 3) throw new ArgumentException("rgb must hold width * height * 3 values.", "rgb");
        int ssX = chroma.SubsamplingX(), ssY = chroma.SubsamplingY();
        (arg.Width, arg.Height, arg.ChromaWidth, arg.ChromaHeight) = (width, height, (width + ssX) >> ssX, (height + ssY) >> ssY);
        (arg.StepX, arg.StepY) = (Step(arg.ChromaWidth, width), Step(arg.ChromaHeight, height));
        return arg;
    }

    /// <summary>The 16.16 position step for <paramref name="chroma"/> samples over <paramref name="output"/> pixels.</summary>
    private static int Step(int chroma, int output) => ((chroma << 16) + (output >> 1)) / output;

    /// <summary>The luma weights of red and blue in a matrix (H.273's code), or null for one that is not known here.</summary>
    internal static (double Red, double Blue)? LumaWeights(int matrixCoefficients) => matrixCoefficients switch
    {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        2 or 5 or 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 => (0.2627, 0.0593),
        _ => null,
    };

    /// <summary>Whether <see cref="Convert"/> knows a matrix.</summary>
    internal static bool Knows(int matrixCoefficients) => matrixCoefficients == 0 || LumaWeights(matrixCoefficients) != null;

    /// <summary>The kernels' numbers for a matrix, a range and a bit depth.</summary>
    internal static YuvToRgbArg Matrix(int matrixCoefficients, bool fullRange, int bitDepth)
    {
        if (bitDepth is not (8 or 10 or 12)) throw new ArgumentOutOfRangeException(nameof(bitDepth), "Samples have 8, 10 or 12 bits.");
        var arg = new YuvToRgbArg
        {
            BitDepth = bitDepth,
            Black = fullRange ? 0 : 16 << (bitDepth - 8),
            Range = fullRange ? (1 << bitDepth) - 1 : 219 << (bitDepth - 8),
            LumaScale = (fullRange ? 8192 : 9539) << (17 - bitDepth),   // 8192 * 255 / 219
            IsRgb = matrixCoefficients == 0 ? 1 : 0,
        };
        if (matrixCoefficients == 0) return arg;
        var (kr, kb) = LumaWeights(matrixCoefficients) ?? throw new ArgumentOutOfRangeException(nameof(matrixCoefficients),
            "The matrix is 0 (G, B, R), 1 (BT.709), 2 (unspecified), 4 (FCC), 5 or 6 (BT.601), 7 (SMPTE 240M) or 9 (BT.2020).");
        // the factors for the studio range with 16 fraction bits; for the full range 224 / 255 of those, cut off; then 13 bits
        int Factor(double f)
        {
            int c = (int)Math.Round(f * 255 / 224 * 65536);
            return fullRange ? c * 224 / 255 : c;
        }
        double kg = 1 - kr - kb;
        arg.RV = (Factor(2 * (1 - kr)) + 4) >> 3;
        arg.GU = (4 - Factor(2 * kb * (1 - kb) / kg)) >> 3;
        arg.GV = (4 - Factor(2 * kr * (1 - kr) / kg)) >> 3;
        arg.BU = (Factor(2 * (1 - kb)) + 4) >> 3;
        return arg;
    }

    /// <summary>
    /// The two chroma taps of output index <paramref name="o"/> on an axis of <paramref name="n"/> chroma samples, weights
    /// out of <paramref name="k"/> (16384 across, 4096 down).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Taps(int o, int n, int inc, int k, out int c0, out int w0, out int c1, out int w1)
    {
        int xp = o * inc + ((inc - 1) >> 1) - 32768;
        if (n < 4)
        {
            int t = (xp + 32768) >> 16;
            if (t < 0) t = 0;
            if (t > n - 1) t = n - 1;
            c0 = t; c1 = t; w0 = k; w1 = 0;
            return;
        }
        int i = xp >> 16, r = 0;
        if (xp < 0) i = -1;
        else
        {
            int f = xp & 0xFFFF;
            if (f >= 65405) i++;                        // just below an integer: the next sample, whole
            else r = (f * k + 32768) >> 16;
        }
        if (i < 0) { c0 = 0; c1 = 0; w0 = k; w1 = 0; }
        else if (i >= n - 1) { c0 = n - 1; c1 = n - 1; w0 = k; w1 = 0; }
        else { c0 = i; c1 = i + 1; w0 = k - r; w1 = r; }
    }

    /// <summary>A 16-bit little-endian sample.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int S16(ArrayView<byte> p, int i) => p[i << 1] | (p[(i << 1) + 1] << 8);

    /// <summary>Chroma of 8 bits at 17 bits (value * 512).</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Chroma8(ArrayView<byte> p, int row0, int row1, int hc0, int hw0, int hc1, int hw1, int vw0, int vw1)
    {
        int top = (hw0 * p[row0 + hc0] + hw1 * p[row0 + hc1]) >> 3;
        int bottom = (hw0 * p[row1 + hc0] + hw1 * p[row1 + hc1]) >> 3;
        return (vw0 * top + vw1 * bottom) >> 14;
    }

    /// <summary>Chroma of 10 or 12 bits at 17 bits: <paramref name="cut"/> = the depth - 5 leaves 19 bits a row, whose sum with 12-bit weights stays below 2^31.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Chroma16(ArrayView<byte> p, int row0, int row1, int hc0, int hw0, int hc1, int hw1, int vw0, int vw1, int cut)
    {
        int top = (hw0 * S16(p, row0 + hc0) + hw1 * S16(p, row0 + hc1)) >> cut;
        int bottom = (hw0 * S16(p, row1 + hc0) + hw1 * S16(p, row1 + hc1)) >> cut;
        return (vw0 * top + vw1 * bottom) >> 14;
    }

    /// <summary>
    /// One channel: clip((t + du * cu + dv * cv + 8192) >> 14, 0, 65535), with every factor split at 9 bits so every term fits an int (equal to the 64-bit form for every
    /// input).
    /// </summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Channel(int t, int du, int dv, int cu, int cv)
    {
        int x = (t >> 9) + cu * (du >> 9) + cv * (dv >> 9);
        int z = 8192 + (t & 511) + cu * (du & 511) + cv * (dv & 511);
        return Clip((x + (z >> 9)) >> 5, 65535);
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static int Clip(int v, int most) => v < 0 ? 0 : v > most ? most : v;

    /// <summary>A pixel's channels from its luma and its chroma at 17 bits.</summary>
    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pixel(int luma, int u, int v, YuvToRgbArg p, out int r, out int g, out int b)
    {
        if (p.IsRgb != 0)
        {
            // each plane has the pixel's own sample
            int cut = 17 - p.BitDepth;
            r = Clip((v >> cut) - p.Black, p.Range);
            g = Clip(luma - p.Black, p.Range);
            b = Clip((u >> cut) - p.Black, p.Range);
        }
        else
        {
            int t = (luma - p.Black) * p.LumaScale, du = u - 65536, dv = v - 65536;
            r = Channel(t, du, dv, 0, p.RV);
            g = Channel(t, du, dv, p.GU, p.GV);
            b = Channel(t, du, dv, p.BU, 0);
        }
    }

    [MethodImpl(MethodImplOptions.AggressiveInlining)]
    private static void Pixel8(int index, ArrayView<byte> planes, YuvToRgbArg p, out int r, out int g, out int b)
    {
        int y = index / p.Width, x = index - y * p.Width;
        Taps(x, p.ChromaWidth, p.StepX, 16384, out int hc0, out int hw0, out int hc1, out int hw1);
        Taps(y, p.ChromaHeight, p.StepY, 4096, out int vr0, out int vw0, out int vr1, out int vw1);
        int row0 = p.Width * p.Height + vr0 * p.ChromaWidth, row1 = p.Width * p.Height + vr1 * p.ChromaWidth, next = p.ChromaWidth * p.ChromaHeight;
        int u = Chroma8(planes, row0, row1, hc0, hw0, hc1, hw1, vw0, vw1);
        int v = Chroma8(planes, row0 + next, row1 + next, hc0, hw0, hc1, hw1, vw0, vw1);
        Pixel(planes[index], u, v, p, out r, out g, out b);
    }

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void From8BitsKernel(Index1D index, ArrayView<byte> planes, ArrayView<float> rgb, YuvToRgbArg p, float scale)
    {
        Pixel8(index, planes, p, out int r, out int g, out int b);
        int o = index * 3;
        rgb[o] = r * scale;
        rgb[o + 1] = g * scale;
        rgb[o + 2] = b * scale;
    }

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void From16BitsKernel(Index1D index, ArrayView<byte> planes, ArrayView<float> rgb, YuvToRgbArg p, float scale)
    {
        int i = index, y = i / p.Width, x = i - y * p.Width;
        Taps(x, p.ChromaWidth, p.StepX, 16384, out int hc0, out int hw0, out int hc1, out int hw1);
        Taps(y, p.ChromaHeight, p.StepY, 4096, out int vr0, out int vw0, out int vr1, out int vw1);
        int row0 = p.Width * p.Height + vr0 * p.ChromaWidth, row1 = p.Width * p.Height + vr1 * p.ChromaWidth, next = p.ChromaWidth * p.ChromaHeight;
        int u = Chroma16(planes, row0, row1, hc0, hw0, hc1, hw1, vw0, vw1, p.BitDepth - 5);
        int v = Chroma16(planes, row0 + next, row1 + next, hc0, hw0, hc1, hw1, vw0, vw1, p.BitDepth - 5);
        Pixel(S16(planes, i), u, v, p, out int r, out int g, out int b);
        int o = i * 3;
        rgb[o] = r * scale;
        rgb[o + 1] = g * scale;
        rgb[o + 2] = b * scale;
    }

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void ToUInt16Kernel(Index1D index, ArrayView<byte> planes, ArrayView<int> rgb, YuvToRgbArg p)
    {
        Pixel8(index, planes, p, out int r, out int g, out int b);
        int o = index * 3;
        rgb[o] = r;
        rgb[o + 1] = g;
        rgb[o + 2] = b;
    }
}

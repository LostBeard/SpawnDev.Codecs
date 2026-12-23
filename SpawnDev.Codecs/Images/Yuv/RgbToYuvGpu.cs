// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// Float RGB -> YUV planes in any chroma format (4:2:0, 4:2:2, 4:4:0, 4:4:4), with 8, 10 or 12 bits a sample and the matrix of a colour space, or the RGB
// values themselves as G, B, R planes (matrix 0, for lossless RGB). The formulas are those of ITU-R BT.601, BT.709, BT.2020 and SMPTE 240M:
//   Y = kr R + kg G + kb B (16 .. 235, times 4 or 16 above 8 bits), Cb = (B - Y) / (2 (1 - kb)), Cr = (R - Y) / (2 (1 - kr)) (16 .. 240)
// from R, G, B as they are (no other primaries, no other transfer curve). A chroma sample is made of the mean of the pixels it stands for.
//
// Integers, so every backend gives the same planes: a value is 0 .. 65536 (x * 65536 is exact in a float), the matrix has one row for each plane, scaled so that
// white fills 31 bits. 8-bit planes start from the bytes WebPRgbaToYuvGpu gets, x * 255 without its fraction, as ComfyUI saves a picture; deeper ones from the floats.
// WebPRgbaToYuvGpu stays the way to 8-bit 4:2:0 with BT.601 (libwebp's planes, byte for byte): it averages chroma in linear light.

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Images.Yuv;

/// <summary>What <see cref="RgbToYuvGpu"/>'s kernel needs to know of the picture and its matrix.</summary>
public struct RgbToYuvArg
{
    /// <summary>The picture's size, its floats a pixel (1: grey), the planes' bits a sample.</summary>
    public int Width, Height, Channels, BitDepth;
    /// <summary>log2 of the pixels a chroma sample has across and down.</summary>
    public int SsX, SsY;
    /// <summary>The matrix: what red, green and blue add to each plane, in 1 / 2^(31 - BitDepth) of a step for a value of 1 / 65536.</summary>
    public int YR, YG, YB, UR, UG, UB, VR, VG, VB;
    /// <summary>What black has in the first plane and grey in the others, with the rounding.</summary>
    public int YBase, ChromaBase;
}

/// <summary>Converts float RGB on the accelerator to YUV planes of any chroma format, bit depth and matrix.</summary>
public sealed class RgbToYuvGpu
{
    private readonly Accelerator _accelerator;
    private Action<Index1D, ArrayView<float>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, RgbToYuvArg> _convert = null!;
    private Task? _kernelsLoad;

    /// <summary>A converter on <paramref name="accelerator"/>. Compiles nothing: await <see cref="EnsureKernelsAsync"/> before <see cref="Convert"/>.</summary>
    public RgbToYuvGpu(Accelerator accelerator) => _accelerator = accelerator ?? throw new ArgumentNullException(nameof(accelerator));

    /// <summary>Load the kernel once.</summary>
    public Task EnsureKernelsAsync()
    {
        if (_kernelsLoad == null || _kernelsLoad.IsFaulted || _kernelsLoad.IsCanceled)
            _kernelsLoad = KernelLoadBatch.RunAsync(_accelerator, async () => _convert = await _accelerator.LoadAutoGroupedStreamKernelAsync<
                Index1D, ArrayView<float>, ArrayView<byte>, ArrayView<byte>, ArrayView<byte>, RgbToYuvArg>(ConvertKernel));
        return _kernelsLoad;
    }

    /// <summary>The bytes of the first plane and of each of the others.</summary>
    public static (long Luma, long Chroma) PlaneBytes(int width, int height, ChromaSampling chroma, int bitDepth)
    {
        int ssX = chroma.SubsamplingX(), ssY = chroma.SubsamplingY(), bytes = bitDepth > 8 ? 2 : 1;
        return ((long)width * height * bytes, (long)((width + ssX) >> ssX) * ((height + ssY) >> ssY) * bytes);
    }

    /// <summary>
    /// Queue the conversion of <paramref name="rgb"/> (<paramref name="width"/> x <paramref name="height"/> pixels of <paramref name="channels"/> floats: R, G, B; R, G, B, A, of
    /// which A does not count; or 1, grey), values 0 to 1, into tightly packed planes (<see cref="PlaneBytes"/>; above 8 bits two bytes a sample, little endian). Synchronize
    /// before reading them.
    /// </summary>
    /// <param name="matrixCoefficients">H.273's matrix code: 1 BT.709, 5 or 6 BT.601, 7 SMPTE 240M, 9 BT.2020, all in the studio range; 0: planes of G, B and R in the full range (4:4:4 only).</param>
    public void Convert(ArrayView<float> rgb, int channels, int width, int height, ChromaSampling chroma, int bitDepth, int matrixCoefficients,
        ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane)
    {
        if (width <= 0) throw new ArgumentOutOfRangeException(nameof(width));
        if (height <= 0) throw new ArgumentOutOfRangeException(nameof(height));
        if (channels is not (1 or 3 or 4)) throw new ArgumentOutOfRangeException(nameof(channels), "A pixel has 1, 3 or 4 floats.");
        if (chroma is < ChromaSampling.Yuv420 or > ChromaSampling.Yuv444) throw new ArgumentOutOfRangeException(nameof(chroma));
        long values = (long)width * height * channels;
        if (values > int.MaxValue) throw new ArgumentOutOfRangeException(nameof(width), "picture too large");
        if (rgb.Length < values) throw new ArgumentException("rgb too short.", nameof(rgb));
        var arg = Matrix(matrixCoefficients, bitDepth);
        if (matrixCoefficients == 0 && chroma != ChromaSampling.Yuv444) throw new ArgumentException("Planes of G, B and R are 4:4:4.", nameof(chroma));
        var (luma, each) = PlaneBytes(width, height, chroma, bitDepth);
        if (yPlane.Length < luma) throw new ArgumentException("yPlane too short.", nameof(yPlane));
        if (uPlane.Length < each) throw new ArgumentException("uPlane too short.", nameof(uPlane));
        if (vPlane.Length < each) throw new ArgumentException("vPlane too short.", nameof(vPlane));
        (arg.Width, arg.Height, arg.Channels, arg.SsX, arg.SsY) = (width, height, channels, chroma.SubsamplingX(), chroma.SubsamplingY());
        _convert((int)(bitDepth > 8 ? each / 2 : each), rgb, yPlane, uPlane, vPlane, arg);
    }

    /// <summary>The kernel's matrix. White gives 235 (times 4 or 16) exactly and grey no colour: the rows' sums are exact, green takes what rounding leaves.</summary>
    internal static RgbToYuvArg Matrix(int matrixCoefficients, int bitDepth)
    {
        if (bitDepth is not (8 or 10 or 12)) throw new ArgumentOutOfRangeException(nameof(bitDepth), "Samples have 8, 10 or 12 bits.");
        int half = 1 << (30 - bitDepth);
        if (matrixCoefficients == 0)
        {
            int all = ((1 << bitDepth) - 1) << (15 - bitDepth);
            return new() { BitDepth = bitDepth, YG = all, UB = all, VR = all, YBase = half, ChromaBase = half };
        }
        var (kr, kb) = matrixCoefficients switch
        {
            1 => (0.2126, 0.0722),
            5 or 6 => (0.299, 0.114),
            7 => (0.212, 0.087),
            9 => (0.2627, 0.0593),
            _ => throw new ArgumentOutOfRangeException(nameof(matrixCoefficients), "The matrix is 0 (G, B, R), 1 (BT.709), 5 or 6 (BT.601), 7 (SMPTE 240M) or 9 (BT.2020)."),
        };
        const int luma = 219 << 7, chroma = 224 << 7;   // 219 and 224 steps of 8 bits: 2^23 / 65536 for each, and the same at every depth
        int yr = (int)Math.Round(kr * luma), yb = (int)Math.Round(kb * luma);
        int ur = (int)Math.Round(-kr / (2 * (1 - kb)) * chroma), vb = (int)Math.Round(-kb / (2 * (1 - kr)) * chroma);
        return new()
        {
            BitDepth = bitDepth,
            YR = yr, YG = luma - yr - yb, YB = yb,
            UR = ur, UG = -chroma / 2 - ur, UB = chroma / 2,
            VR = chroma / 2, VG = -chroma / 2 - vb, VB = vb,
            YBase = (16 << 23) + half, ChromaBase = (128 << 23) + half,
        };
    }

    /// <summary>One thread for each chroma sample: it writes the first plane's samples of its one, two or four pixels, then its own two.</summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void ConvertKernel(Index1D index, ArrayView<float> rgb, ArrayView<byte> yPlane, ArrayView<byte> uPlane, ArrayView<byte> vPlane, RgbToYuvArg p)
    {
        int i = index, across = (p.Width + p.SsX) >> p.SsX, row = i / across;
        int x0 = (i - row * across) << p.SsX, y0 = row << p.SsY, next = p.Channels == 1 ? 0 : 1, shift = 31 - p.BitDepth;
        int r = 0, g = 0, b = 0;
        for (int dy = 0; dy <= p.SsY; dy++)
            for (int dx = 0; dx <= p.SsX; dx++)
            {
                // past an odd edge: its last pixels again
                int x = x0 + dx, y = y0 + dy;
                bool inside = (x < p.Width) & (y < p.Height);
                x = x < p.Width ? x : p.Width - 1;
                y = y < p.Height ? y : p.Height - 1;
                int pixel = y * p.Width + x, at = pixel * p.Channels;
                int red = Value(rgb[at], p.BitDepth), green = Value(rgb[at + next], p.BitDepth), blue = Value(rgb[at + 2 * next], p.BitDepth);
                r += red;
                g += green;
                b += blue;
                if (inside) Store(yPlane, pixel, (red * p.YR + green * p.YG + blue * p.YB + p.YBase) >> shift, p.BitDepth);
            }
        int log = p.SsX + p.SsY, half = (1 << log) >> 1;
        r = (r + half) >> log;
        g = (g + half) >> log;
        b = (b + half) >> log;
        Store(uPlane, i, (r * p.UR + g * p.UG + b * p.UB + p.ChromaBase) >> shift, p.BitDepth);
        Store(vPlane, i, (r * p.VR + g * p.VG + b * p.VB + p.ChromaBase) >> shift, p.BitDepth);
    }

    /// <summary>A float as 0 .. 65536 (not a number: 0). For 8-bit planes the value of the byte it is saved as.</summary>
    private static int Value(float x, int bitDepth)
    {
        x = x > 0f ? (x < 1f ? x : 1f) : 0f;
        int saved = (int)(x * 255f), whole = (int)(x * 65536f);
        return bitDepth == 8 ? (saved * 65536 + 127) / 255 : whole;
    }

    private static void Store(ArrayView<byte> plane, int i, int v, int bitDepth)
    {
        if (bitDepth == 8) plane[i] = (byte)v;
        else
        {
            plane[2 * i] = (byte)v;
            plane[2 * i + 1] = (byte)(v >> 8);
        }
    }
}

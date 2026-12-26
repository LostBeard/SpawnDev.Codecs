// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// YUV 4:2:0 in the studio range -> RGB, bit-exact with what ComfyUI's LoadVideo node produces: the common case of YuvToRgbGpu, whose kernels do the work
// (Docs/comfyui-loadvideo-yuv-to-rgb.md has the measurements and the rules).

using ILGPU;
using ILGPU.Runtime;
using SpawnDev.Codecs.Video;

namespace SpawnDev.Codecs.Images.Yuv;

/// <summary>
/// The YUV -> RGB matrix (studio range) of <see cref="Yuv420ToRgb16Gpu"/>: what libswscale (ComfyUI's LoadVideo) uses for
/// a stream tagged with it; untagged streams take swscale's default, BT.601.
/// </summary>
public enum Yuv420Matrix
{
    /// <summary>BT.601 (swscale's default; matrix_coefficients 5, 6 and unspecified).</summary>
    Bt601,
    /// <summary>BT.709 (matrix_coefficients 1).</summary>
    Bt709,
}

/// <summary>
/// Converts YUV 4:2:0 planes on the accelerator to RGB the way ComfyUI's LoadVideo does (16-bit RGB, bilinear chroma,
/// studio range), as float32 in [0, 1] (<c>value * (1f / 65535f)</c>) or as the 16-bit integers. <see cref="YuvToRgbGpu"/> takes every
/// other format too.
/// </summary>
public sealed class Yuv420ToRgb16Gpu
{
    /// <summary>Largest width or height.</summary>
    public const int MaxDimension = YuvToRgbGpu.MaxDimension;

    private readonly YuvToRgbGpu _general;

    /// <summary>Bind to <paramref name="accelerator"/>. Compiles nothing: await <see cref="EnsureKernelsAsync"/> first.</summary>
    public Yuv420ToRgb16Gpu(Accelerator accelerator) => _general = new YuvToRgbGpu(accelerator);

    /// <summary>Load the kernels once (awaited load: the compile yields to the browser's event loop first).</summary>
    public Task EnsureKernelsAsync() => Task.WhenAll(_general.EnsureKernelsAsync(), _general.EnsureUInt16KernelAsync());

    /// <summary>Bytes of a tight 4:2:0 picture: Y (width x height), then U, then V ((width + 1) / 2 x (height + 1) / 2).</summary>
    public static long PlanarBytes(int width, int height) => YuvToRgbGpu.PlanarBytes(width, height, ChromaSampling.Yuv420, 8);

    /// <summary>
    /// Queue the conversion of a tight 4:2:0 picture (<see cref="PlanarBytes"/>: Y, U, V; the layout
    /// Vp9DecoderGpu writes) to float32 RGB, interleaved (H x W x 3, ComfyUI's IMAGE layout for one frame), by BT.601; synchronize
    /// before reading <paramref name="rgb"/>. Await <see cref="EnsureKernelsAsync"/> once before the first call.
    /// </summary>
    public void ConvertToFloat(ArrayView<byte> planes, int width, int height, ArrayView<float> rgb)
        => ConvertToFloat(planes, width, height, rgb, Yuv420Matrix.Bt601, 8);

    /// <summary>
    /// <see cref="ConvertToFloat(ArrayView{byte}, int, int, ArrayView{float})"/> with the stream's matrix and bit depth:
    /// 8, or 10 or 12 with 16-bit little-endian samples (the planes then hold 2 * <see cref="PlanarBytes"/> bytes).
    /// </summary>
    public void ConvertToFloat(ArrayView<byte> planes, int width, int height, ArrayView<float> rgb, Yuv420Matrix matrix, int bitDepth)
        => _general.Convert(planes, width, height, ChromaSampling.Yuv420, bitDepth, matrix == Yuv420Matrix.Bt709 ? 1 : 6, fullRange: false, rgb);

    /// <summary>As <see cref="ConvertToFloat(ArrayView{byte}, int, int, ArrayView{float})"/>, writing the 16-bit values (0..65535) as ints.</summary>
    public void ConvertToUInt16(ArrayView<byte> planes, int width, int height, ArrayView<int> rgb)
        => _general.ConvertToUInt16(planes, width, height, ChromaSampling.Yuv420, 6, fullRange: false, rgb);
}

// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP8 keyframe decoder, FULL keyframe syntax, 100% accelerator resident. Decodes what real encoders (libwebp, libvpx)
// write: B_PRED with all ten sub-modes and their contexts, all 16x16 and chroma modes, segmentation (map + per-segment
// quantizer and loop-filter level, absolute or delta), mb_no_coeff_skip, 1/2/4/8 token partitions with the partition size
// table, per-frame coefficient probability updates, quantizer deltas, and the in-loop deblocking filter (normal and
// simple, sharpness, mode/ref deltas). The v1 decoder (Vp8KeyframeDecoderGpu) only decodes what OUR encoder emits.
//
// The pipeline (header, modes, tokens, intra wavefront, loop filter, crop) is Vp8FullKernels', shared with the stream
// decoder Vp8DecoderGpu; a key frame resets everything a stream inherits, so each call decodes independently. Truncated or
// corrupt input throws Vp8DecodeException with the specific reason: the bool decoders detect reads past the end of their
// partition on the accelerator.
//
// API: three overloads funnelling into the ArrayView1D one (see Vp8KeyframeDecoderGpu): ArrayView1D (frame already on the
// accelerator, planes written into caller views), managed (ReadOnlyMemory in, byte[] planes out), browser TypedArray
// (JS bytes in, JS Uint8Array planes out, nothing enters the .NET heap).

using System.Runtime.Versioning;
using ILGPU;
using ILGPU.Runtime;
using SpawnDev.ILGPU;
using SpawnDev.SpawnJS.JSObjects;

namespace SpawnDev.Codecs.Video.Vp8;

/// <summary>Full-syntax VP8 keyframe decoder on the accelerator.</summary>
/// <remarks>Not thread-safe: one in-flight decode per instance (the staging buffer is shared across calls).</remarks>
public sealed class Vp8FullKeyframeDecoderGpu : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly Vp8FullKernels _kernels;
    private readonly Vp8FullStreamState _state;

    // Grow-only staging for the encoded bytes of the managed and TypedArray overloads.
    private readonly StageBuffer<byte> _stageIn;

    /// <summary>Upload the constant tables onto <paramref name="accelerator"/>. Compiles no kernels (see <see cref="EnsureKernelsAsync"/>).</summary>
    public Vp8FullKeyframeDecoderGpu(Accelerator accelerator)
    {
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernels = new Vp8FullKernels(accelerator);
        _state = new Vp8FullStreamState(accelerator);
        _stageIn = new StageBuffer<byte>(accelerator);
    }

    /// <summary>
    /// Load every kernel the decode uses, once (awaited loads: each compile yields to the browser's event loop first).
    /// The decode calls it itself; call it early to keep the first decode from waiting for the compiles.
    /// </summary>
    public Task EnsureKernelsAsync() => _kernels.EnsureKernelsAsync();

    /// <summary>Luma plane size in bytes for a <paramref name="width"/> x <paramref name="height"/> picture.</summary>
    public static long GetLumaPlaneSize(int width, int height) => (long)width * height;

    /// <summary>Chroma plane size in bytes (each of Cb, Cr) for a <paramref name="width"/> x <paramref name="height"/> picture.</summary>
    public static long GetChromaPlaneSize(int width, int height) => (long)((width + 1) / 2) * ((height + 1) / 2);

    // ------------------------------------------------------------------
    // Frame tag (the 10 uncompressed bytes: plain integer fields per RFC 6386 section 9.1)
    // ------------------------------------------------------------------

    private static Vp8FrameTag ParseTag(ReadOnlySpan<byte> h)
    {
        if (h.Length < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        if ((h[0] & 1) != 0) throw Vp8DecodeException.From(Vp8DecodeError.NotKeyFrame);
        if (h[3] != 0x9D || h[4] != 0x01 || h[5] != 0x2A) throw Vp8DecodeException.From(Vp8DecodeError.BadStartCode);
        var tag = Vp8FrameTagParser.Parse(h.Slice(0, 10));
        if (tag.Width is not > 0 || tag.Height is not > 0) throw Vp8DecodeException.From(Vp8DecodeError.ZeroSize);
        if ((int)tag.Version > 3) throw Vp8DecodeException.From(Vp8DecodeError.UnsupportedVersion);
        return tag;
    }

    /// <summary>
    /// Read and validate the uncompressed header of an encoded keyframe that is on the accelerator (a 10-byte readback).
    /// Use the returned size to allocate the output planes.
    /// </summary>
    /// <exception cref="Vp8DecodeException">The header is not a decodable keyframe header.</exception>
    public async Task<Vp8FrameTag> ReadFrameTagAsync(ArrayView1D<byte, Stride1D.Dense> encoded)
    {
        if (encoded.Length < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        byte[] header = await DeviceTransfer.DownloadAsync(encoded, 10);
        return ParseTag(header);
    }

    // ------------------------------------------------------------------
    // ArrayView1D overload: the implementation
    // ------------------------------------------------------------------

    /// <summary>
    /// Decode an encoded VP8 keyframe that is already on the accelerator into caller-owned plane views. Only the 10-byte
    /// header and the 128-int meta block cross to the host.
    /// </summary>
    /// <param name="encoded">The encoded keyframe (may be longer than <paramref name="encodedLength"/>).</param>
    /// <param name="encodedLength">Number of valid bytes in <paramref name="encoded"/>.</param>
    /// <param name="yOut">Receives the luma plane, tightly packed; at least <see cref="GetLumaPlaneSize"/> bytes.</param>
    /// <param name="uOut">Receives the Cb plane, tightly packed; at least <see cref="GetChromaPlaneSize"/> bytes.</param>
    /// <param name="vOut">Receives the Cr plane, tightly packed; at least <see cref="GetChromaPlaneSize"/> bytes.</param>
    /// <returns>The parsed frame tag (width, height, ...).</returns>
    /// <exception cref="Vp8DecodeException">The frame is truncated or corrupt; <see cref="Vp8DecodeException.Error"/> says how.</exception>
    public async Task<Vp8FrameTag> DecodeKeyFrameAsync(
        ArrayView1D<byte, Stride1D.Dense> encoded, int encodedLength,
        ArrayView1D<byte, Stride1D.Dense> yOut,
        ArrayView1D<byte, Stride1D.Dense> uOut,
        ArrayView1D<byte, Stride1D.Dense> vOut)
    {
        if (encodedLength < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        if (encodedLength > encoded.Length) throw new ArgumentOutOfRangeException(nameof(encodedLength));
        var tag = await ReadFrameTagAsync(encoded);
        if (10L + tag.FirstPartitionSize > encodedLength) throw Vp8DecodeException.From(Vp8DecodeError.FirstPartitionExceedsFrame);
        await DecodeCoreAsync(encoded, encodedLength, tag, yOut, uOut, vOut);
        return tag;
    }

    private async Task DecodeCoreAsync(
        ArrayView1D<byte, Stride1D.Dense> encoded, int encodedLength, Vp8FrameTag tag,
        ArrayView1D<byte, Stride1D.Dense> yOut,
        ArrayView1D<byte, Stride1D.Dense> uOut,
        ArrayView1D<byte, Stride1D.Dense> vOut)
    {
        int width = tag.Width!.Value;
        int height = tag.Height!.Value;
        int mbCols = (width + 15) / 16;
        int mbRows = (height + 15) / 16;
        int workWidth = mbCols * 16, workHeight = mbRows * 16;
        int uvWorkWidth = mbCols * 8, uvWorkHeight = mbRows * 8;
        int uvWidth = (width + 1) / 2, uvHeight = (height + 1) / 2;

        long yBytes = GetLumaPlaneSize(width, height);
        long uvBytes = GetChromaPlaneSize(width, height);
        if (yOut.Length < yBytes) throw new ArgumentException($"yOut must hold {yBytes} bytes.", nameof(yOut));
        if (uOut.Length < uvBytes) throw new ArgumentException($"uOut must hold {uvBytes} bytes.", nameof(uOut));
        if (vOut.Length < uvBytes) throw new ArgumentException($"vOut must hold {uvBytes} bytes.", nameof(vOut));

        // A picture that is already macroblock-aligned decodes straight into the caller's planes; otherwise the grid is
        // decoded into working planes and cropped on the accelerator.
        bool aligned = width == workWidth && height == workHeight;
        MemoryBuffer1D<byte, Stride1D.Dense>? wY = null, wU = null, wV = null;
        try
        {
            ArrayView1D<byte, Stride1D.Dense> yT, uT, vT;
            if (aligned)
            {
                yT = yOut.SubView(0, yBytes);
                uT = uOut.SubView(0, uvBytes);
                vT = vOut.SubView(0, uvBytes);
            }
            else
            {
                wY = _accelerator.Allocate1D<byte>((long)workWidth * workHeight);
                wU = _accelerator.Allocate1D<byte>((long)uvWorkWidth * uvWorkHeight);
                wV = _accelerator.Allocate1D<byte>((long)uvWorkWidth * uvWorkHeight);
                yT = wY.View; uT = wU.View; vT = wV.View;
            }

            var job = new Vp8FullFrameJob(encoded, encodedLength, KeyFrame: true, (int)tag.Version, tag.FirstPartitionSize, width, height);
            int[] meta = await _kernels.DecodeFrameAsync(_state, job, yT, uT, vT);
            if (meta[Vp8FullMeta.Error] != 0) throw Vp8DecodeException.From((Vp8DecodeError)meta[Vp8FullMeta.Error]);

            if (!aligned)
            {
                _kernels.Crop.Run(wY!.View, 0, workWidth, yOut, 0, width, height);
                _kernels.Crop.Run(wU!.View, 0, uvWorkWidth, uOut, 0, uvWidth, uvHeight);
                _kernels.Crop.Run(wV!.View, 0, uvWorkWidth, vOut, 0, uvWidth, uvHeight);
                // Drain before the scoped buffers dispose: on the browser backends a dispatch that still references a freed
                // buffer reads freed memory.
                await _accelerator.SynchronizeAsync();
            }
        }
        finally
        {
            wY?.Dispose();
            wU?.Dispose();
            wV?.Dispose();
        }
    }

    /// <summary>
    /// The wavefront diagonal a macroblock is reconstructed and loop-filtered on. A macroblock needs its left, top, top-left
    /// and top-right neighbours finished, so all of those must be on EARLIER diagonals, and two macroblocks on one diagonal
    /// must not touch each other's pixels (public so the schedule can be property-tested; see the recon and loop filter kernels).
    /// </summary>
    public static int WaveDiagonal(int mbRow, int mbCol) => mbCol + Vp8FullMeta.WaveRowWeight * mbRow;

    /// <summary>The macroblock rows on wavefront diagonal <paramref name="d"/> (column = d - WaveRowWeight * row): rows rowLo .. rowLo + count - 1.</summary>
    public static void GetWaveRows(int d, int mbCols, int mbRows, out int rowLo, out int count) => WaveRange(d, mbCols, mbRows, out rowLo, out count);

    private static void WaveRange(int d, int mbCols, int mbRows, out int rowLo, out int count)
    {
        int lo = d - (mbCols - 1);
        rowLo = lo > 0 ? (lo + Vp8FullMeta.WaveRowWeight - 1) / Vp8FullMeta.WaveRowWeight : 0;
        int rowHi = Math.Min(mbRows - 1, d / Vp8FullMeta.WaveRowWeight);
        count = rowHi - rowLo + 1;
    }

    /// <summary>Number of wavefront launches for a picture of the given macroblock size.</summary>
    public static int GetWaveCount(int mbCols, int mbRows) => mbCols + Vp8FullMeta.WaveRowWeight * (mbRows - 1);

    // ------------------------------------------------------------------
    // Managed overload
    // ------------------------------------------------------------------

    /// <summary>
    /// Decode an encoded VP8 keyframe to YUV planes (managed in, managed out: a terminal CPU source/sink; in a browser prefer
    /// the <see cref="TypedArray"/> overload).
    /// </summary>
    /// <exception cref="Vp8DecodeException">The frame is truncated or corrupt.</exception>
    public async Task<Vp8KeyframeDecoderGpu.DecodedFrame> DecodeKeyFrameAsync(ReadOnlyMemory<byte> encoded)
    {
        if (encoded.Length < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        var tag = ParseTag(encoded.Span.Slice(0, 10));
        if (10L + tag.FirstPartitionSize > encoded.Length) throw Vp8DecodeException.From(Vp8DecodeError.FirstPartitionExceedsFrame);
        _stageIn.Ensure(encoded.Length);
        DeviceTransfer.Upload(_stageIn.View, encoded.Span);

        int width = tag.Width!.Value, height = tag.Height!.Value;
        using var dY = _accelerator.Allocate1D<byte>(GetLumaPlaneSize(width, height));
        using var dU = _accelerator.Allocate1D<byte>(GetChromaPlaneSize(width, height));
        using var dV = _accelerator.Allocate1D<byte>(GetChromaPlaneSize(width, height));
        await DecodeCoreAsync(_stageIn.View, encoded.Length, tag, dY.View, dU.View, dV.View);

        var yPlane = await DeviceTransfer.DownloadAsync(dY.View, dY.Length);
        var uPlane = await DeviceTransfer.DownloadAsync(dU.View, dU.Length);
        var vPlane = await DeviceTransfer.DownloadAsync(dV.View, dV.Length);
        return new Vp8KeyframeDecoderGpu.DecodedFrame(yPlane, uPlane, vPlane, width, height);
    }

    // ------------------------------------------------------------------
    // TypedArray overload (browser: bulk bytes stay in JS)
    // ------------------------------------------------------------------

    /// <summary>
    /// Decode an encoded VP8 keyframe held in a JS typed array (browser accelerators only). The bytes go to the GPU with
    /// <c>CopyFromJS</c> and the planes come back as JS <see cref="Uint8Array"/>s; none of it enters the .NET heap. The
    /// caller disposes the result.
    /// </summary>
    /// <exception cref="NotSupportedException">The accelerator is not a browser accelerator.</exception>
    /// <exception cref="Vp8DecodeException">The frame is truncated or corrupt.</exception>
    [SupportedOSPlatform("browser")]
    public async Task<Vp8KeyframeDecoderGpu.DecodedFrameJS> DecodeKeyFrameAsync(TypedArray encoded)
    {
        ArgumentNullException.ThrowIfNull(encoded);
        long length = encoded.ByteLength;
        if (length < 10) throw Vp8DecodeException.From(Vp8DecodeError.TooShort);
        _stageIn.Ensure(length);
        DeviceTransfer.Upload(_stageIn.View, encoded);

        var tag = await ReadFrameTagAsync(_stageIn.View);
        if (10L + tag.FirstPartitionSize > length) throw Vp8DecodeException.From(Vp8DecodeError.FirstPartitionExceedsFrame);
        int width = tag.Width!.Value, height = tag.Height!.Value;
        using var dY = _accelerator.Allocate1D<byte>(GetLumaPlaneSize(width, height));
        using var dU = _accelerator.Allocate1D<byte>(GetChromaPlaneSize(width, height));
        using var dV = _accelerator.Allocate1D<byte>(GetChromaPlaneSize(width, height));
        await DecodeCoreAsync(_stageIn.View, (int)length, tag, dY.View, dU.View, dV.View);

        var y = await DeviceTransfer.DownloadUint8ArrayAsync(dY.View, dY.Length);
        var u = await DeviceTransfer.DownloadUint8ArrayAsync(dU.View, dU.Length);
        var v = await DeviceTransfer.DownloadUint8ArrayAsync(dV.View, dV.Length);
        return new Vp8KeyframeDecoderGpu.DecodedFrameJS(y, u, v, width, height);
    }

    /// <summary>Release the staging buffer, the state buffers and the constant tables.</summary>
    public void Dispose()
    {
        _kernels.Dispose();
        _state.Dispose();
        _stageIn.Dispose();
    }
}

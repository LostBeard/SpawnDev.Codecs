// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt).
//
// VP9 uncompressed frame header emit kernel. Single-thread dispatch;
// emits the bit-exact uncompressed header for a v1 keyframe (DC_PRED-
// only, single tile, LF disabled, default probs, baseQIndex sweep).
//
// The uncompressed header is RAW BITS (MSB-first byte packing), not
// bool-coded, so we use Vp9BitWriterGpu instead of the bool encoder.
// The compressed header that follows starts on a byte boundary because
// the uncompressed header pads to byte alignment before terminating;
// the bool-coded compressed header simply picks up at outLen bytes.
//
// Layout matches Vp9KeyframeEncoder.BuildUncompressedHeader exactly.
//
// Tile-info width-handling: VP9 spec sec 6.2.14 computes min/max
// log2_tile_cols from mi_cols. We inline that derivation rather than
// porting Vp9TileInfoParser.GetTileNBits, keeping the kernel self-
// contained. The constants come from Vp9TileInfo:
//   MiBlockSizeLog2  = 3
//   MinTileWidthSb64 = 4
//   MaxTileWidthSb64 = 64
//
// Frame metadata is fixed for v1 keyframes (Profile 0 / Bt601 color
// space / no LF / no segmentation / studio range), so the kernel
// hard-codes those bit patterns. Only width, height, baseQIndex, and
// firstPartitionSize vary per frame.

using ILGPU;
using ILGPU.Runtime;

namespace SpawnDev.Codecs.Video.Vp9;

/// <summary>
/// VP9 uncompressed frame header emit kernel. Writes the bit-exact
/// uncompressed header for a v1 keyframe to a GPU output buffer.
/// </summary>
public sealed class Vp9FrameUncompressedHeaderKernel : IDisposable
{
    private readonly Accelerator _accelerator;
    private readonly Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int, int, int, int, int> _kernel;
    private Action<Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int, int, int, int>? _batchKernel;   // loaded by the first batch

    /// <summary>WebGPU: builds the pipeline a single frame uses now (<see cref="KernelLoadBatch.BuildPipelinesAsync"/>).</summary>
    internal Task BuildPipelinesAsync() => KernelLoadBatch.BuildPipelinesAsync(_accelerator, Vp9FrameUncompressedHeaderEmitKernel);

    /// <summary>Compile.</summary>
    public Vp9FrameUncompressedHeaderKernel(Accelerator accelerator)
    {
        using var kernelLoads = KernelLoadBatch.Scope(accelerator);
        ArgumentNullException.ThrowIfNull(accelerator);
        _accelerator = accelerator;
        _kernel = accelerator.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int, int, int, int, int>(Vp9FrameUncompressedHeaderEmitKernel);
    }

    /// <summary>Batch: extent=N, each thread emits one frame's uncompressed header.</summary>
    public void RunBatch(
        ArrayView<byte> outBuf, ArrayView<long> outLen,
        ArrayView<long> firstPartitionSizeView,
        int width, int height, int baseQIndex,
        int frameCount, int outBufStride, int tileLog2 = 0)
    {
        if (frameCount <= 0) throw new ArgumentOutOfRangeException(nameof(frameCount));
        var kernel = KernelLoadBatch.OnFirstUse(_accelerator, ref _batchKernel, static a => a.LoadAutoGroupedStreamKernel<
            Index1D, ArrayView<byte>, ArrayView<long>, ArrayView<long>, int, int, int, int, int>(Vp9FrameUncompressedHeaderEmitBatchKernel));
        kernel(frameCount, outBuf, outLen, firstPartitionSizeView,
            width, height, baseQIndex, outBufStride, tileLog2);
    }

    private static void Vp9FrameUncompressedHeaderEmitBatchKernel(
        Index1D idx,
        ArrayView<byte> outBuf, ArrayView<long> outLen,
        ArrayView<long> firstPartitionSizeView,
        int width, int height, int baseQIndex, int outBufStride, int tileLog2)
    {
        int f = idx.X;
        var fOut = outBuf.SubView((long)f * outBufStride, outBufStride);
        var fOutLen = outLen.SubView(f, 1);
        var fFps = firstPartitionSizeView.SubView(f, 1);
        EmitBody(fOut, fOutLen, fFps, width, height, baseQIndex, tileLog2, 0, 0);
    }

    /// <summary>
    /// Emit the uncompressed header reading firstPartitionSize from a GPU buffer.
    /// This is the GPU-resident path used by the encoder integration: the
    /// compressed header length is in <paramref name="firstPartitionSizeView"/>[0]
    /// (the same buffer the compressed-header kernel wrote it to), so the host
    /// does not need to sync + read it back to launch this kernel.
    /// <paramref name="loopFilter"/>: the loop filter's level (0: off) + 64 * its sharpness. <paramref name="refreshContext"/> 1: the next frames start from the
    /// probabilities this one leaves (refresh_frame_context).
    /// </summary>
    public void Run(
        ArrayView<byte> outBuf,
        ArrayView<long> outLen,
        ArrayView<long> firstPartitionSizeView,
        int width, int height,
        int baseQIndex, int tileLog2 = 0, int loopFilter = 0, int refreshContext = 0)
    {
        if (outLen.Length < 1) throw new ArgumentException("outLen must hold 1 entry.", nameof(outLen));
        if (firstPartitionSizeView.Length < 1) throw new ArgumentException("firstPartitionSizeView must hold 1 entry.", nameof(firstPartitionSizeView));
        if (outBuf.Length < 32)
            throw new ArgumentException("outBuf must hold at least 32 bytes for the v1 keyframe header.", nameof(outBuf));
        _kernel(1, outBuf, outLen, firstPartitionSizeView, width, height, baseQIndex, tileLog2, loopFilter, refreshContext);
    }

    /// <summary>
    /// Convenience overload for tests / standalone callers that already have
    /// firstPartitionSize on the host - allocates a 1-element scratch view,
    /// uploads, dispatches.
    /// </summary>
    public async Task RunAsync(
        ArrayView<byte> outBuf,
        ArrayView<long> outLen,
        int width, int height,
        int baseQIndex,
        int firstPartitionSize)
    {
        using var scratch = _accelerator.Allocate1D<long>(1);
        scratch.View.CopyFromCPU(new[] { (long)firstPartitionSize });
        Run(outBuf, outLen, scratch.View, width, height, baseQIndex);
        await _accelerator.SynchronizeAsync();
    }

    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    private static void Vp9FrameUncompressedHeaderEmitKernel(
        Index1D _,
        ArrayView<byte> outBuf,
        ArrayView<long> outLenOut,
        ArrayView<long> firstPartitionSizeView,
        int width, int height,
        int baseQIndex, int tileLog2, int loopFilter, int refreshContext)
    {
        EmitBody(outBuf, outLenOut, firstPartitionSizeView, width, height, baseQIndex, tileLog2, loopFilter, refreshContext);
    }

    private static void EmitBody(
        ArrayView<byte> outBuf,
        ArrayView<long> outLenOut,
        ArrayView<long> firstPartitionSizeView,
        int width, int height,
        int baseQIndex, int tileLog2, int loopFilter, int refreshContext)
    {
        int firstPartitionSize = (int)firstPartitionSizeView[0];
        var bw = Vp9BitWriterGpu.Init();

        // frame_marker f(2) = 0b10
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0b10u, 2);

        // profile = 0 -> two bits (low, high) = (0, 0)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // show_existing_frame = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // frame_type = KEY_FRAME = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // show_frame = 1
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 1u, 1);

        // error_resilient_mode = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // sync_code 0x49 0x83 0x42 (Vp9SyncCode.Byte0/1/2)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0x49u, 8);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0x83u, 8);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0x42u, 8);

        // color_config (profile 0): color_space(3) = Bt601(1), color_range(1) = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 1u, 3); // Vp9ColorSpace.Bt601 = 1
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1); // color_range = 0

        // frame_width_minus_1 f(16), frame_height_minus_1 f(16)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(width - 1) & 0xFFFFu, 16);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(height - 1) & 0xFFFFu, 16);

        // render_and_frame_size_different = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // refresh_frame_context, frame_parallel_decoding_mode = 0,
        // frame_context_idx f(2) = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)refreshContext, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 2);

        // loop_filter_params: filter_level(6) + sharpness_level(3) +
        // mode_ref_delta_enabled(1)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(loopFilter & 63), 6);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(loopFilter >> 6), 3);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // quantization_params: base_q_idx(8) + 3 delta-present flags = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(baseQIndex & 0xFF), 8);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // segmentation_params: enabled f(1) = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);

        // tile_info (tileLog2 0: the fewest tile columns, one tile row)
        Vp9TileHeaderGpu.Write(ref bw, outBuf, width, tileLog2);

        // first_partition_size f(16): byte length of compressed header.
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(firstPartitionSize & 0xFFFF), 16);

        // Byte-align so the compressed header starts on a byte boundary.
        Vp9BitWriterGpu.PadToByte(ref bw, outBuf);

        outLenOut[0] = bw.OutLen;
    }

    /// <summary>Release kernel resources.</summary>
    public void Dispose() { /* auto-grouped */ }
}

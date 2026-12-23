// SpawnDev.Codecs is licensed under MIT (see LICENSE.txt). See NOTICE.md for upstream attributions.
//
// VP9 encoder, the uncompressed header of inter frames (Plans/PLAN-VP9-Encoder-Inter-Frames.md), written as the decoder reads it
// (Decoder/Vp9HeaderReader.ReadFrame: libvpx v1.17.0 vp9_decodeframe.c read_uncompressed_header). The compressed header: Vp9ProbabilityUpdate.
//
// The frames this encoder writes: non-key, shown, error_resilient_mode = 1 (so: every probability at libvpx's
// defaults, no backward adaptation, no previous-frame MV candidates) or adapting, LAST in slot 0, GOLDEN and ALTREF
// in slots 1 and 2, no sign bias (one reference a block), the frame size taken from the reference, quarter-pel
// MVs, the EIGHTTAP filter for every block or a filter of each block's own, no segmentation.

using ILGPU;
using SpawnDev.Codecs.Video.Vp8;

namespace SpawnDev.Codecs.Video.Vp9;

internal static class Vp9InterHeaderKernels
{
    /// <summary>
    /// One thread: the uncompressed header of an inter frame; <paramref name="firstPartitionSize"/>[0] = the compressed
    /// header's length (on the accelerator, from <see cref="Vp9ProbabilityUpdate.CompressedHeaderKernel"/>). Its length to
    /// <paramref name="outLen"/>[0]. <paramref name="loopFilter"/>: the level (0: off) + 64 * the sharpness.
    /// <paramref name="switches"/>: 1 error_resilient_mode, 2 every block says its interpolation filter, 4 a hidden frame, 8 the next frame does not start from
    /// this one's probabilities. <paramref name="references"/>: the slots this frame is stored in (a bit each), then from bit 8 the slots of LAST, GOLDEN and ALTREF
    /// (3 bits each), from bit 17 the sign biases of GOLDEN and ALTREF.
    /// </summary>
    [global::SpawnDev.ILGPU.PrecompiledKernel(global::ILGPU.Runtime.AcceleratorType.WebGPU, "WebGPU-Dekker-Subgroups-NativeF16")]
    public static void UncompressedHeaderKernel(Index1D index, ArrayView<byte> outBuf, ArrayView<long> outLen, ArrayView<long> firstPartitionSize,
        int width, int baseQIndex, int switches, int tileLog2, int loopFilter, int references)
    {
        int errorResilient = switches & 1, filterSelect = (switches >> 1) & 1, hidden = (switches >> 2) & 1, forget = (switches >> 3) & 1;
        var bw = Vp9BitWriterGpu.Init();
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0b10u, 2);   // frame_marker
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 2);      // profile 0 (low bit, high bit)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);      // show_existing_frame
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 1u, 1);      // frame_type: non-key
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(1 - hidden), 1);   // show_frame
        // error_resilient_mode 1: every probability at its default in every frame, no reset_frame_context bits.
        // 0: the frame starts from the saved context 0 and adapts it (reset_frame_context = 0: nothing is reset)
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)errorResilient, 1);
        if (hidden != 0) Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);   // intra_only: only hidden frames say it
        if (errorResilient == 0) Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 2);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(references & 0xFF), 8);   // refresh_frame_flags
        // ref_frame_idx (3 bits) + sign_bias (1 bit) for LAST (never biased), GOLDEN, ALTREF
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)((((references >> 8) & 7) << 9) | (((references >> 11) & 7) << 5) | (((references >> 17) & 1) << 4)
            | (((references >> 14) & 7) << 1) | ((references >> 18) & 1)), 12);
        // frame_size_with_refs: found_ref for the first reference (the size is the reference's), then
        // render_and_frame_size_different = 0
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 1u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);      // allow_high_precision_mv
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)filterSelect, 1);   // is_filter_switchable
        if (filterSelect == 0) Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 1u, 2);   // raw_interpolation_filter: 1 = EIGHTTAP
        // not error resilient: refresh_frame_context (1: the adapted context is saved), frame_parallel_decoding_mode
        // = 0 (the decoder counts and adapts); error resilient: neither bit is coded
        if (errorResilient == 0) Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)((1 - forget) << 1), 2);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 2);      // frame_context_idx
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(loopFilter & 63), 6);   // loop filter level
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(loopFilter >> 6), 3);   // sharpness
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);      // mode_ref_delta_enabled
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)(baseQIndex & 0xFF), 8);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 3);      // no y_dc / uv_dc / uv_ac delta
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, 0u, 1);      // segmentation off
        // tile_info (tileLog2 0: the fewest tile columns, one tile row)
        Vp9TileHeaderGpu.Write(ref bw, outBuf, width, tileLog2);
        Vp9BitWriterGpu.WriteBits(ref bw, outBuf, (uint)((int)firstPartitionSize[0] & 0xFFFF), 16);
        Vp9BitWriterGpu.PadToByte(ref bw, outBuf);
        outLen[0] = bw.OutLen;
    }
}

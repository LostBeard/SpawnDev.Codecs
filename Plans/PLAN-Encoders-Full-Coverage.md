# PLAN: the video encoders to full coverage (2026-12-15)

The decoders cover their codecs (VP8; VP9 profiles 0..3; AV1 Main / High). The encoders do not. TJ's goal: 100% of each
codec's options, not only key frames. This plan lists what each encoder lacks and the order to close it. Every step ends
with the output decoding to the encoder's own reconstruction byte for byte in OUR decoder AND the reference decoder
(libvpx / libaom built from source in _ext), on every backend, and is logged in _TestStats.

## Where each encoder stands (read from the code and its architecture doc)
- **AV1** (`Av1KeyframeEncoderGpu`, Plans/AV1-GPU-encoder-architecture.md): key frames only; DC_PRED, 16x16 blocks;
  forward transforms, quantization, Daala range coder, tiles in parallel, level signalling. No other intra modes, no
  inter frames, no loop filter / CDEF / restoration, no CDF adaptation, fixed quantizer.
- **VP8** (`Vp8KeyframeEncoderGpu`, Plans/VP8-GPU-encoder-architecture.md): key frames only; DC_PRED (Y and UV), no
  B_PRED / V / H / TM, no segmentation, one token partition, no loop filter, no mb_no_skip_coeff, default probabilities,
  no inter frames.
- **VP9** (`Vp9EncoderGpu`): key + inter frames with motion search, parallel entropy coding, tiles; profile 0, fixed
  quantizer (`QIndexFromCrf` maps a crf to one qindex; no rate control).

## Order
1. **AV1 inter frames** (the biggest gap, and SpawnGen writes AV1): single reference (LAST) translation MVs from a
   motion search (reuse Vp9MotionSearchKernels' pyramid design), NEWMV / NEARESTMV / GLOBALMV, the MV stack the
   decoder already computes (Av1MvRef: share it), inter prediction from the decoder's Av1InterPred, the inter
   coefficient path, reference refresh; key frame interval; the frame header's inter fields. Checked by
   Av1DecoderGpu + libaom aomdec MD5 == the encoder's reconstruction.
2. **AV1 intra modes + loop filter / CDEF**: the directional / smooth / paeth modes (the decoder's Av1IntraPred), the
   deblocking filter and CDEF with fixed strengths (the decoder's kernels) so the reconstruction matches.
3. **VP8 inter frames + the missing intra modes + loop filter**: the VP8 decoder (1.1.16) has every tool; the encoder
   reuses its prediction / filter kernels.
4. **Rate control** (all three): a target bitrate / crf that matches what libvpx / libaom give for the same crf.
5. **VP9 profiles 1..3 encoding** (4:4:4, 10 / 12-bit: the decoder's IVp9Bits split shows the way).

Each step gets its own section with checkboxes when it starts.

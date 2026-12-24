# PLAN: VP9 inter frames in the encoder

Item 3 of `PLAN-ComfyUI-Video-IO.md` (file size for 121-frame Wan clips). Started 2026-11-12 (Geordi).
Licensing: libvpx v1.17 (BSD-3) may be ported; FFmpeg and ComfyUI are black boxes only.

## Design (decided 2026-11-12)

**The encoder writes the full decoder's own layouts and runs the decoder's reconstruction kernels on them.**
A frame's mode info (`Vp9Mi` records + grid), block table and eobs (`Vp9PLayout`), dequantized coefficients (`dq`) and
frame buffers (`Vp9FrameBuffersGpu` pool) are exactly what `Vp9TileParserGpu` would produce from the bitstream the
encoder writes. So the reference frame the encoder keeps is what any decoder reconstructs, through the same kernels
(`Vp9ReconKernels.InterPredictKernel`, `InterResidualKernel`, later `Vp9LoopFilterKernels`), and a test proves it frame
by frame (encoder buffer == `Vp9DecoderGpu` output == external decoder).

**A frame whose blocks are all inter needs no wavefront.** Motion search, prediction, forward transform and residual
add run one thread per block / transform block; only the entropy pass is serial (resumable, bounded launches).

Per inter frame (host = coordinator; class `Vp9EncoderGpu`, stateful, composes `Vp9KeyframeEncoderGpu` for key frames,
whose reconstruction is written straight into the pool):

| # | Kernel | Thread | New / reused |
|---|---|---|---|
| 1 | PlanePadKernel | pixel | reused |
| 2 | InterSetup: mi records + grid + block table for the fixed 16x16 leaves (edge leaves 16x8 / 8x16 / 8x8) | 16x16 position | new |
| 3 | Motion search: MV per leaf into `Vp9Mi.Mv0` (stage 2; stage 1 = zero) | leaf | new |
| 4 | `InterPredictKernel`: prediction into the new frame buffer | 4x4 unit | decoder's, unchanged |
| 5 | Forward: source - prediction, FDCT, quantize -> levels (entropy input), dq + eob (decoder layout) | transform block | new |
| 6 | `InterResidualKernel`: residual added in place = the reconstruction | 4x4 unit | decoder's, unchanged |
| 7 | Inter entropy: partition, skip, is_inter, ref, inter mode (`FindMvRefs` on the mi it reads back), MV, tokens; writes `Mode` and `Skip` into mi | frame, resumable | new (mirror of `ReadInterBlockModeInfo`) |
| 8 | Compressed header, uncompressed header (non-key), assemble | 1 | extended |

Bitstream choices, stage 1-3: `error_resilient_mode = 1` (default probabilities every frame, no backward adaptation,
no previous-frame MV candidates), single reference LAST (all three ref slots = slot 0, refresh 0xFF, sign bias 0),
`interp_filter = EIGHTTAP` (not switchable), `allow_high_precision_mv = 0` (quarter-pel MVs), tx_mode ALLOW_32X32,
segmentation off, loop filter level 0, one tile. Fixed quantizer (same q index as the key frames).

## Stages (each: decodable, verified on every backend, then the next)

1. [ ] **Reference plumbing + P-frame syntax.** `Vp9EncoderGpu`; key frame recon in the pool; kernels 2, 4-8; skip
   flag when a leaf has no coefficients; NEARESTMV / NEARMV / ZEROMV / NEWMV chosen in the entropy pass from the
   leaf's MV; MV coding.
   - [x] Code + test `Vp9EncoderGpu_InterFrames_DecoderMatchesEncoderReconstruction` (4affcf4): CPU accelerator,
     red-checked (7 mutations red).
   - [x] External decoder: ffmpeg 8.1 (black box) decodes the clips to the encoder's reconstruction (d9c74f4).
   - [x] CUDA, Velocity, WebGPU lanes (2026-11-12, 418c5b6, ILGPU 5.4.30): VelocityCodecsTests 6/6,
     CudaCodecsTests 6/6, WebGPUCodecsTests 6/6 on `Vp9EncoderGpu_` + `VideoFileEncoderGpu_` (WebGPU: probe of one
     test alone first; no device loss, GPU process peak 1.25 GB). Not run: Wasm and OpenCL lanes (release sweep).
     - [x] Offline WGSL screen + compile-only probe by Data (2026-11-12, ILGPU 5.4.30, RTX 4070 D3D12): all kernels
       valid; the entropy step is 19,464 inlined lines (below three kernels the WebGPU lane already runs), compiles
       in 3.1 s, GPU process peak 342 MB. Nothing was dispatched: run-time behaviour is still unproven there.
   - [ ] Browser's own VP9 decoder in the browser lanes.
   - [x] `VideoFileEncoderGpu` uses it: `VideoFileEncodeOptions.KeyFrameInterval` (default 128); only key frames
     are sync samples (MP4 stss, WebM keyframe flag == the bitstream's frame type); each inter frame within 1 dB of
     the same frame coded as a key frame. CPU accelerator, red-checked (5 mutations).
   - [x] `VideoFileEncoderGpu`: frames already on the accelerator (one ArrayView, N x H x W x 3): the managed
     overload's file byte for byte on the CPU accelerator and CUDA, red-checked.
   - [x] `VideoFileEncoderGpu` TypedArray overload (`IReadOnlyList<Float32Array>` -> `Uint8Array`): the managed
     overload's file byte for byte on WebGPU (`VideoFileEncoderGpu_TypedArrayOverload_MatchesManaged`).
2. [ ] **Motion search.** Pyramid full-pel search (+-38 pixels), half / quarter-pel refinement and a merge with the
   neighbours' MVs, scored with the decoder's own predictor (`Vp9MotionSearchKernels`, d9c74f4).
   - [x] Code + tests on the CPU accelerator: a moving picture's inter frames are 41-42% of zero motion's at q 40.
   - [x] The search finds the motion (`Vp9EncoderGpu_MotionSearch_FindsTheMotion`): a picture moving by a known
     amount, every leaf inside the picture has exactly that MV: (3, 2), (-29, 22), (26, -30), (2.5, -1.5),
     (-0.75, 4.25) pixels per frame. Red-checked on the CPU accelerator, 8 mutations, each red in the case aimed
     at it: full-pel result dropped (also the shrink assertion), 1/4 size level off, full size level off, half-pel
     off, quarter-pel off, merge candidates off, NEWMV charge off. Not red-checked: the 1/2 size level (no case
     isolates it).
   - [x] CUDA, Velocity, WebGPU lanes (with stage 1's, above).
   - [x] Measured on real clips (`DemoConsole vp9-encode-bench <clip.webm>`, CUDA, 2026-11-12, 48 frames each,
     round-to-nearest quantizer): comfyui_vp9_512x512_crf10 with inter frames is 53% / 50% / 47% / 42% of key frames
     only at q 20 / 40 / 60 / 100 (RGB PSNR within 0.11 dB). Speed on the RTX 4070: 9.6 to 15 frames/s at 512x512
     (key frames only: 5.9 to 10).
     Parity gap, stated plainly: libvpx's own file of that clip (crf 10) is 695 KB; ours at q 40 was 1.82 MB with
     round to nearest and is 1.10 MB with the dead zone below. Key frames are DC_PRED 16x16 only (2.3 bits/pixel
     at q 40).
   - [ ] The search's cost settings (`Vp9MArg.LengthCost`, `NewMvCost`) on real clips.
     Known: on a still picture with fresh noise in every frame (+-3) 3 of 120 leaves take a quarter-pel MV and the
     inter frames are 0.4% larger than zero motion's (2.5% without the NEWMV charge): the charge is a little low.
   - [x] Inter quantizer dead zone (`Vp9ForwardQuantizerGpu.QuantizeBlockDeadZone`, `Vp9EncoderGpu.InterZbinQ7` /
     `InterRoundQ7` = 100 / 48, in 1/128 of a step). Rate-distortion sweep on two real clips, q 20 to 130, seven
     settings: at equal luma PSNR 100 / 48 needs 33% (512x512) and 39% (832x480) fewer bytes than round to
     nearest, at equal RGB PSNR 23% and 28% fewer; best of the seven on both clips and both measures. 86 / 42
     (libvpx-like): 30% / 35%. Wider dead zones (to 120) gain nothing in luma and lose in chroma. No decay over
     the clip (last 8 frames within 0.1 dB of the worst frame). Guard test
     `Vp9EncoderGpu_InterDeadZone_SmallerThanRoundToNearest` (red-checked, 3 mutations). The old key
     frame path still rounds to nearest (its CPU reference mirrors it byte for byte).
   - [x] Intra dead zone and both lambda divisors (2026-12-23, `Bench_Vp9EncoderGpu_RateDistortionAgainstLibvpx`, two
     real clips, 8 frames): intra 16 with 80 / 48 and inter 8 with 100 / 48 need 3.9 and 6.5 % fewer bytes at equal luma
     PSNR than 8 with 64 / 64 and 16 with 100 / 48; the key frame alone 2.4 and 5.3 % fewer. Against libvpx (as the
     bench sets it) files need +32.9 and +22.9 %, the key frame alone +1.8 and +2.5 %.
3. [ ] **Large skipped partitions** (32x32 / 64x64 when all leaves under them are skipped with one MV).
4. [ ] **Backward adaptation + previous-frame MV candidates** (`error_resilient_mode = 0`; counts written by the
   entropy pass; the decoder's `Vp9AdaptKernels`).
   - [x] Code (2026-11-12): the encoder owns a `Vp9FrameContextsGpu` (the decoder's class): BeginFrame, its own
     compressed header read back by the decoder's reader, the entropy pass codes with that context (coefficient
     probabilities too: `Vp9BlockCoefEncoderGpu.EncodeBlockAdaptive`) and counts every symbol in the decoder's
     FRAME_COUNTS layout (kept in the pass's state buffer: no extra binding), Adapt + EndFrame after the tiles;
     the entropy pass writes the frame's MV map and `FindMvRefs` reads the previous frame's.
     `Vp9EncoderGpu.ErrorResilient` (default off; on = the error resilient frames of before).
     Key frames are unchanged (refresh_frame_context = 0: the first inter frame starts from the defaults).
   - [x] CPU accelerator: `Vp9EncoderGpu_BackwardAdaptation_SmallerAndDecodes` (12 frames, 192x128 and 70x50, both
     modes): decoder == encoder reconstruction on every frame, the encoder's symbol counts and four saved contexts
     == the decoder's own after every frame, adapting inter frames 88.7% / 90.2% of the error resilient bytes.
     Red-checked: 20 mutations red (every count, the MV map, the context steps); one (the corner block's implied
     SPLIT) is red only through the counts / contexts comparison: no coded symbol depends on it yet.
   - [ ] Velocity, CUDA, WebGPU lanes (NOT run: the entropy step's WGSL grew: screen it first, watchdog on).
   - [x] Measured on the real clips against libvpx (`Bench_Vp9EncoderGpu_RateDistortionAgainstLibvpx`; libvpx "good", cpu-used 0, no lookahead, 8 frames with one key frame,
     Velocity on the RX 590's PC). BD-rate of the files' setting, all frames / the key frame alone, 2026-12-24 (part 92):
     foreman +0.7 / -4.6 %, mobile -4.3 / -2.2 %, news -1.8 / -2.8 %, bbb -4.4 / -4.4 % (part 74, a day before: +16.1, -1.0, +14.4, +16.7 % over all frames).
     Open: longer clips (the golden interval and a hidden alt-ref only count there; libvpx with its lookahead is the harder yardstick).
   - [~] The loop filter (2026-12-23, `Vp9EncoderLoopFilterGpu`): key and inter frames, the decoder's kernels, of none and four levels around libvpx's guess from the
         quantizer (a half, one, two and four times it) the one closest to the source over all planes. One level for the frame, with deltas by reference and mode on request (S7), no segments. Test
         `Vp9EncoderGpu_LoopFilter_DecoderAgreesAndCloserToTheSource`, measurement `Bench_Vp9EncoderGpu_RateDistortionAgainstLibvpx`. Open: what it gains, its time per
         frame (every candidate is a wavefront of superblock columns + 2 * rows launches), Chrome's build time of the filter's pipeline in the encoder.
   - [ ] Forward probability updates in the compressed header (the reader side is already in the loop).
5. [~] **Loop filter** on the reconstruction: stage 4's note, 2026-12-23.
6. [ ] The rest of the format: "All options" below.

## All options (2026-12-23, Geordi)

Goal: every option the decoder reads (`PLAN-Encoders-Full-Coverage.md`). The base is one path for every frame: the layouts of the decoder,
one symbol pass that writes whatever they say, and the choices made by prices.

- [~] **S1, one symbol pass** (`Vp9BlockSymbols`, b507b0c8): every block size, intra and inter blocks, coded transform sizes, all three references,
  switchable filters; contexts from the finished layouts, so every 8x8 position is a thread of its own. The bool coder has a serial mode
  (`Vp8BoolEncoderParallelGpu`, for the CPU accelerator). The old serial walker stays as the oracle (`WalkerEntropy`) until S4.
- [~] **S2, key frames with all ten intra modes** (`Vp9IntraEncodeKernels.IntraWaveKernel`, 99af7aa0): one launch per anti-diagonal of 16x16 blocks,
  luma then chroma: every mode's prediction, transform (DCT / ADST by mode), levels, D + lambda R with exact token prices (`Vp9EncT`), then the best one
  for good. No residual past the picture's edge (fixes the key frames' zero padding below). `IntraModes = false`: the old DC-only frames, to compare with.
  To measure: `IntraLambdaDivisor` (8; 16, 32), `IntraZbinQ7` / `IntraRoundQ7` (64 / 64; 80 / 48), Chrome's build time of the kernel (if it is
  too long: the choice and the final round as two kernels).
- [~] **S3, transform size per block** (TX_MODE_SELECT): 4x4 .. the block's size, for intra blocks (every mode with every size) and inter blocks, by
  `Vp9EncodeCost.Levels`: squared error + lambda * exact token prices. The same function drops a transform block's levels that are not worth their bits, and an inter block
  is skipped when all of its are not. Inter blocks are chosen in parallel, so contexts from other blocks are their middle case (prices only). One compressed
  header writer for all frames. `TransformSizes = false`: the old behaviour (the walker needs it). To measure: `InterLambdaDivisor` with the dead zone.
- [ ] **S4, block sizes.**
  - [~] a. 8x8 blocks (`SmallBlocks`). Inter frames: every 8x8 unit searches a vector of its own (`SmallRefineKernel`); each 16x16 position is predicted and coded as
    one block and as four, and keeps what costs less (`SetupKernel` phases, `ForwardKernel` costs: squared error + lambda * bits with the prices of partitions, modes and
    vectors). Key frames: `IntraWaveKernel` codes the position whole, then its quarters, then the whole again when that is cheaper. To measure: the time of
    the three prediction + transform passes.
  - [~] b. 32x32 / 64x64 inter blocks (`LargeBlocks`, `Vp9LargeBlockKernels`). First only where four blocks had the identical vector, which real clips nearly never have (of about
    100 areas of 32x32 in foreman 0 to 2 stayed whole at every quantizer; libvpx keeps 7 to 51, more the coarser the quantizer). Now an area takes the vector, reference and filter of
    the quarter that predicts all of it best, and also areas with intra positions can become one block (written, not built yet). For each size and shape (d): candidates, their
    errors, the prediction, what it costs.
  - [~] c. 32x32 and 64x64 intra blocks with TX_32X32 or TX_16X16 on key frames (`LargeIntraBlocks`, `Vp9LargeIntraKernels`; written, not built yet): an area's quarters are
    coded, then the area as one block with every mode, and the cheaper stays. The next blocks predict from it, so the anti-diagonals are those of the 64x64 areas, 13 launches
    each (a frame has about three times as many as before). To measure: what it gives, and the time of a key frame. Open: large intra blocks in inter frames.
  - [~] d. Rectangular inter blocks (`RectangularBlocks`; written, not built yet): 16x8 and 8x16 with a vector searched for each half, chosen like the 8x8 blocks; 32x16, 16x32, 64x32
    and 32x64 from their quarters' vectors like b.
    Below 8x8 (`TinyBlocks`; written, not built yet): each 8x8 unit's quarters and halves search vectors (`TinyRefineKernel`), the best of 8x4, 4x8 and 4x4 by its error is coded in
    one more pass, and each unit keeps what costs less. The symbol pass gives each part its mode (`PartCandidates`, append_sub8x8_mvs_for_idx).
    Intra blocks below 8x8 (written, not built yet): the intra wave codes each 8x8 quarter also as four 4x4 with a mode each; equal modes side by side or one above the other make
    it 8x4 or 4x8.
    16x8 and 8x16 intra blocks (written, not built yet): both halves of a 16x16 position with the modes that the whole and their quarters got; what costs least is coded again.
    32x16 to 64x32 intra blocks (written, not built yet): the large intra kernel tries an area as one block and as both kinds of halves and writes only what costs least.
    Large intra blocks in inter frames (written, not built yet): the same kernel, where all positions of an area have intra modes; the waves take the order of key frames only when
    the counts of the intra test allow such an area.
  - [ ] e. then the walker and the old key frame path go.
- [~] **S5, probabilities** (`ForwardUpdates`, `Vp9ProbabilityUpdate`): forward updates in the compressed header from the frame's counts (all tiles are counted before the
  header is written); key frames adapt and save theirs (refresh_frame_context = 1), so the first inter frame starts from them. Open: the choices' prices are those
  from before the update.
- [~] **S6, inter**: intra blocks in inter frames (`IntraBlocks`, `Vp9IntraEncodeKernels.IntraTestKernel`: chosen per 16x16 position in one launch, from the source's
  own neighbours; then the intra wave on the diagonals that have any) and scene cuts in files (`MaxIntraPercent`), both written, not measured;
  interpolation filters (`SwitchableFilters`, `FilterKernel`: each 16x16 position coded with every filter, the cheapest stays; written, not measured: two more passes a
  frame). High-precision vectors (`HighPrecisionVectors`, `VectorFlagsKernel`; written, not built yet): an odd vector can only be coded where the vector a decoder predicts is
  shorter than 8 pixels, and that one is known only after every block is chosen. But it comes from at most three 8x8 units above or left, or from the frame before at the same
  place, so where all those are short in a superblock and the three before it, any vector is legal: two flags a superblock, and the passes after them keep what they say. Once
  the references are chosen, each position's vector is refined to eighths and merged with its neighbours', coded once more, and the cheaper one stays; the 8x8 units search in
  eighths too. Off from quantizer 200 on, as in libvpx. Test `Vp9EncoderGpu_HighPrecisionVectors_DecoderAgreesAndCostsLess`. Open: the limit 200, eighths for two references.
  Golden and altref (`GoldenReferences`, `ReferenceKernel`; written, not measured): golden is the key frame, then every `GoldenInterval`-th inter frame, altref the golden frame before it; each
  older frame gets a motion search and a coding pass, and every 16x16 position keeps the cheapest before it is split or gets a filter. A hidden
  altref of a later picture: S7. Two references for a block (`CompoundPrediction`, `CompoundKernel`; written, not built yet): only in frames whose references have different
  sign biases (VP9 allows no others), so with a hidden later frame. After the single references every 16x16 position is coded with each pair, at most two passes, and keeps one
  that costs less; the header lets blocks have two only when a position took them. Large blocks join such positions; the four 8x8 blocks of a split one have the first
  reference only. The vectors are those found in each reference alone. Test `Vp9EncoderGpu_CompoundPrediction_CostsLessInAFade`. Open: a search of both vectors together,
  two references below 16x16, scaled references.
- [~] **S7, the frame's options**: lossless frames (quantizer 0; written, not built yet): the 4x4 Walsh-Hadamard transform with exact levels for every block size, no loop
  filter, no transform size in the headers; the same kernels, whose choices then compare exact bits (`Vp9EncodeCost.Levels` makes "without its levels" cost more than
  anything). Files: `QIndex` 0. Hidden and repeated frames (`Vp9EncoderGpu.Frame`, `ShowReference`, `EncodeRepeatFrame`; written, not built yet): a frame says
  whether it is shown, which references it becomes, the sign bias of golden and altref, and whether its probabilities are kept; one byte shows a stored picture, and the slots
  change names, nothing is copied. Files: `AltRefInterval` (VP8's too): the hidden frame shares the packet of the next shown one, so MP4 can have it; a key frame right after it
  makes it worthless, and it is dropped. Off by default until measured; repeated source pictures are not looked for.
  The uncompressed header is written on the host from the decoder's description of a frame (`Vp9HeaderWriter`, `Vp9FrameInfo`), every field of it, in all profiles; the
  accelerator puts the compressed header's length in. Loop filter deltas by reference and mode with the sharpness (`Vp9FilterOptions`), quantizer deltas (`Vp9QuantizerDeltas`),
  both in files too (written, not built yet). The filter now runs after the entropy pass: with mode deltas it has to know which mode a block is coded with (a zero vector can
  be NEARESTMV's). Tests `Vp9HeaderWriter_EveryField_IsReadBackByTheDecoder`, `Vp9EncoderGpu_FilterAndQuantizerDeltas_DecodersAgree`, `VideoFileEncoder_Vp9_Settings`.
  Intra-only frames, all four saved contexts and their resets (`Vp9FrameOptions.IntraOnly`, `Context`, `ResetContexts`), `Vp9EncoderGpu.FrameParallel` and `ErrorResilient` (both in
  files too), `ColorSpace`, `FullRange`, `RenderSize` (written, not built yet). Tests `Vp9EncoderGpu_IntraOnlyFramesAndContexts_DecodersShowWhatTheEncoderKeeps`,
  `Vp9EncoderGpu_ColoursAndRenderSize_AreInTheHeaders`. Files stay BT.601: another colour space there needs the RGB conversion for it (VP8, VP9 and AV1 alike).
  Segments (`Vp9EncoderGpu.Segments`, `VideoFileEncodeOptions.Vp9Segments`; written, not built yet): all four features (quantizer, filter level, reference, skip as `Still`), by a map
  of 16x16 positions or by activity, `AdaptiveQuantization`. The frame's map lies behind the grid in the mode info buffer (no further binding in any kernel); what a segment decides
  is in the encoder's arguments (`Vp9IArg.Segments`), so quantizers and lambdas are the block's own everywhere. Map: not sent where decoders have it, else with or without temporal
  prediction, whichever is shorter (`Vp9SegmentKernels.CodingKernel`, `Vp9Segments.Coding`). Tests `Vp9EncoderGpu_Segments_DecodersShowWhatTheEncoderKeeps`,
  `Vp9EncoderGpu_SegmentsWithFrameOptions_DecodersShowWhatTheEncoderKeeps`. The motion search weighs vectors by the frame's quantizer, not the segment's.
  By activity a block has the segment of its own size: that of its 16x16 position, or of the mean over the 32x32 or 64x64 area (`Vp9SegmentKernels.ByActivityKernel`). The first
  version had one segment a position, and blocks kept to it: 23 % more bytes at 320x192, the flat half hardly better. On frame 15 of the four bench clips only 3, 8, 13 and 32 % of the
  32x32 areas had one segment by position. Costs in different segments are compared by what a bit is worth in each (`Vp9InterEncodeKernels.Exchange`), the filter's level goes with
  the step, and `SettleKernel` writes the blocks' segments back into the map. On the test clip (320x192, half flat, half busy) by activity now takes 5.5 % fewer bytes than
  no segments, with 23 % less squared error in the flat half and 53 % more in the busy one, where it shows least (Velocity, 2026-12-24; the first version: 28 % more bytes, 8 % more
  error in the flat half). What it is worth on real clips: bench "adaptive quantization", judged by SSIM.
  Profile 1 (`Vp9EncoderGpu.Chroma`: 4:2:2, 4:4:0, 4:4:4; `ColorSpace` Srgb = G, B, R planes; written, not built yet): the kernels take the chroma planes' subsampling from the decoder's
  arguments (`Vp9RArg.SsX`, `SsY`), transform sizes from `uv_txsize_lookup`; a chroma plane has 4096 >> (SsX + SsY) coefficients a superblock. Plain key frames
  (`Vp9KeyframeEncoderGpu`) stay 4:2:0. Test `Vp9EncoderGpu_ChromaFormats_DecodersShowWhatTheEncoderKeeps`.
  Profiles 2 and 3 (`Vp9EncoderGpu.BitDepth` 10 and 12; written, not built yet): the kernels that touch samples are generic over the decoder's `IVp9Bits`; the 8-bit entries
  stay as they were (precompiled for WebGPU), those for two-byte samples are loaded by the first frame that needs them. Ranges at 12 bits: coefficients (8 x orthonormal) below
  2^20, squares summed in three 32-bit parts, levels kept as shorts (a larger one is clamped and its error counted, so the choice falls on smaller transforms), level * step
  within 8 bits more than the samples, category 6 with 16 and 18 extra bits. Tests `Vp9EncoderGpu_HighBitDepth_`, `_SamePictureAtEveryBitDepth_`, `_FullScaleStepsAt12Bits_`.
  In files (`VideoFileEncodeOptions.Vp9Chroma`, `Vp9BitDepth`, `Vp9ColorSpace`; written, not built yet): `RgbToYuvGpu` makes the planes from the float frames, in integers, so
  that every backend gets the same; files without these options take the old way and stay byte for byte what they were. `vpcC` has the profile, bits, chroma code and
  colours, WebM the VP9 CodecPrivate and a Colour element. MP4 has no code for 4:4:0. Rate control counts steps in 8-bit units.
  The loaders (`WebMVideoLoaderGpu`, `VideoLoaderGpu`) make RGB of every one of these formats again, of AV1's too (`YuvToRgbGpu`; written, not built yet), by the colours the
  frame headers name. Tests `YuvToRgbGpu_EveryFormat_MatchesFfmpeg`, `VideoLoaderGpu_EveryFormat_MatchesFfmpeg`, and the loaded pictures in `VideoFileEncoder_Vp9Formats_`.

## Entropy speed and tiles (2026-11-13, Geordi)

- [x] Parallel entropy (c344843, ad5b64b, b1653c9): `Vp8BoolEncoderParallelGpu` + `Vp9KeyframeSymbolsKernel` +
  `Vp9InterSymbols`, byte-identical to the serial walkers (kept as the oracle and as the CPU-accelerator path,
  `Vp8BoolEncoderParallelGpu.PaysOn`). Green on CPU, Velocity, CUDA, OpenCL, WebGPU, Wasm. CUDA q40, same bytes:
  1920x1080 key 1851 -> 43 ms, inter 836 -> 22 ms; 512x512 key 236 -> 13 ms, inter 112 -> 15 ms (with Data's
  `SerialThreadPlacement` on the per-diagonal wavefront).
- [x] **Tiles** (2026-11-13: done, every lane; default ONE tile: tiles cost inter frames +5..8% bytes and 10-20% time
  here; branch `vp9-multi-tile-entropy` kept on origin as history). Also found: `Vp8BoolEncoderParallelGpu.Prepare`
  grew buffers under queued work of an earlier tile (Wasm RangeError; prepare once for the largest tile).
  Port of branch `vp9-multi-tile-entropy` (2026-05-05, NOT merged: built on the May walker). Found on the way: the key
  frame wavefront predicted from the left across a tile column's start; libvpx has no left neighbour there (fixed,
  `Vp9FrameSequentialEncodeKernel.TileColStartMi`). Reuse: the header's tile bits (tile_cols_log2 increments + terminator unless max,
  tile_rows_log2 0 / 10 / 11) and the frame layout (every tile but the last prefixed by its 4-byte big-endian size).
  Do NOT reuse its `GetTileOffsetSb` / `GetTileColRange`: it rounds an mi offset up to a superblock, libvpx
  `get_tile_offset` is `((idx * sb_cols) >> log2) << 3` (min mis). 1920 wide, 4 tile columns: the branch gives
  [0,8) [8,15) [15,23) [23,30), libvpx [0,7) [7,15) [15,22) [22,30); its test asserts the wrong values. Use master's
  formula (decoder `Vp9ParseKernels.Tiles.cs:341`, `Vp9ReconKernels.cs:234`, References `Vp9TileLayout`).
  Steps, each green with tiles off by default:
  1. Header kernels (key `Vp9FrameUncompressedHeaderKernel`, inter `Vp9HeaderWriter` since 2026-12-23):
     log2TileCols / log2TileRows arguments.
  2. Assembler: multi-tile layout, one thread per output byte like the current one (the branch's is one thread).
  3. Tile-major slot order (tile row, tile col, superblock raster inside the tile); one coder stream per tile.
  4. Contexts at tile boundaries (libvpx decode_tiles): left contexts (entropy, partition) restart at every tile
     column start per superblock row; above contexts are cleared once per frame (not per tile row); inter: the left
     mode-info neighbour is unavailable at a tile column start, MV candidates stay inside the tile's columns
     (`BlockPos.MiColStart / MiColEnd`). In both symbol kernels AND both serial walkers.
  5. Default: the most tile columns the width allows (libvpx's default `--tile-columns 6`), tile rows 0. Tests: both
     entropy paths byte-identical per tile layout, Vp9DecoderGpu (bit-exact libvpx) and ffmpeg decode every layout,
     widths where sb_cols is not a multiple of the tile count (e.g. 1920 / 4 tiles, 1912).
- [ ] VP9 key wavefront, Data's AV1 stage-1 shape (`Plans/AV1-GPU-encoder-architecture.md`, "Parallel inside a tile,
  stage 1"): lanes per diagonal in one group + barrier, working areas in device memory (may retire the WebGPU
  per-launch wait WORKAROUND), a barrier-free entry point for the CPU accelerators. 1080p wavefront is 31 of 43 ms.
- [ ] Re-bench CPU / Velocity on ILGPU 5.4.32 (tier-0 fix) and measure Wasm parallel vs serial; revisit `PaysOn`.

## Found on the way (owned, not yet fixed)
- Key frame compressed header (`Vp9FrameCompressedHeaderKernel` and its CPU reference): after tx_mode it writes 4
  zero bits at probability 128 where the syntax has 5 (the TX_MODE_SELECT bit + 4 coefficient update flags).
  Every decoder reads the same values because every later symbol of that header is a zero (the coded value sits at
  the bottom of the range), so files are valid; the inter header writes the exact sequence. Fix both writers
  together, with the byte comparison tests, when the key frame path is next touched.
- `ForwardKernel` on WebGPU: 59% of its inlined lines are emulated 64-bit operations (144 `i64_mul_i32` in the
  16x16 butterflies; Data's screen, 2026-11-12). libvpx's 8-bit build does this transform in 32 bits
  (`tran_high_t` = int32 without high bit depth), so 32-bit math should be exact here: change it under the byte
  comparison tests of the key frame encoder (same helpers).
- Source planes are zero padded to the 64 grid: at pictures that are not a multiple of 8 the padded strip inside
  the last 8x8 costs bits on every frame. INTER FRAMES FIXED 2026-11-12 (no residual past the picture's edge, the
  motion search scores only pixels inside it): inter / key bytes went from 66% / 72% / 101% to 36% / 33% / 23% at
  80x50 / 70x50 / 200x9; guard in `Vp9EncoderGpu_InterFrames_DecoderMatchesEncoderReconstruction`, red-checked.
  KEY FRAMES: dropped with S2's kernel (99af7aa0); only the old DC-only path (`IntraModes = false`) still codes it.

## Tests (per stage)
- Every frame: encoder's frame buffer == `Vp9DecoderGpu` output (no drift over a clip, sizes with every edge leaf
  shape: 80x50, 72x64, 70x50, 200x9).
- Black-box external decode: ffmpeg on the desktop (md5 of decoded planes == ours), the browser's VP9 decoder in the
  browser lanes.
- Fidelity vs the source per frame (no PSNR decay over the clip).
- File size vs key-frame-only at the same q index (recorded in `_TestStats`, the number this item exists for).
- Red-check each guard.

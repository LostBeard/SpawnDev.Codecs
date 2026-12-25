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
   - [ ] R1 `VideoFileEncodeOptions.VideoBitrate`: one pass, an average over the file, `QIndex` the finest quantizer allowed (`VideoRateControl`: complexity of key
     and inter frames from the frames coded, what the file is ahead or behind paid back over two seconds). Written 2026-12-23, tests not run yet.
   - [ ] R2 the AV1 encoder takes a quantizer for each frame and keeps its reference (`Av1InterFrameEncoder_QuantizerOfEachFrame`). Right on Velocity (2026-12-24), GPUs to come.
   - [ ] R3 a largest size for a frame / a buffer model (constant bitrate, for streaming). R3a DONE in `VideoRateControl` (`bufferSeconds`, `Fits`, `Coarser`; simulated clips: no
      frame larger than what the player holds, at most 5 % of the frames coded again), `VideoFileEncodeOptions.VideoBufferSeconds`. R3b written 2026-12-23, right on Velocity (CUDA, OpenCL, WebGPU, Wasm to come): each encoder can
      code its last inter frame again (`UndoFrame`). AV1 swaps `_reference` / `_frame` back and, with adapting probabilities, the kept
      context (two buffers take turns); VP9 `_refBuffer`, `_sinceKey`, `_lastFrameType` and the saved frame contexts (adapted in place: a copy before each frame); VP8 the slots, `_sinceGolden`,
      `_segmentRestart` and the kept probabilities (a copy before each frame). Tests: `Vp8 / Vp9 / Av1InterFrameEncoder_UndoneFrame_IsCodedAsNew`
      (a frame coded coarser, undone and coded again = the frame coded once), `VideoFileEncoder_Vp8 / Vp9 / Av1_FitsThePlayersBuffer`.
   - [ ] R4 `VideoFileEncodeOptions.VideoTwoPass`: the first pass is R1's, for the average alone; `VideoTwoPassRateControl` plans from its log (one step for the file, key frames
     finer, busy content coarser by complexity^0.2; with a buffer, stretches between full and empty share one factor) and follows what the frames take. Second pass: the first's key
     frames, no trial inter frames at cuts. Simulated clips: no loss on steady ones, 0.4 to 4 dB on clips that change. Written 2026-12-23, tests not run yet.
   - [ ] R5 crf that gives libvpx's / libaom's quality. First the measurement: `Bench_VideoFileEncoder_Vp8 / Vp9 / Av1_QualityOfCrf` (which quantizer gives the PSNR of ffmpeg's crf N; key
     frames finer by `KeyStepRatio`, default 1, worth it?). Then `VideoFileEncodeOptions.Crf` from its numbers; `QIndex` stays one quantizer for every frame. Bench written 2026-12-23, not run yet.
     2026-12-25, READ FROM LIBAOM'S HEADERS (foreman_cif, 17 frames, one pass, no frames ahead, crf 15 / 25 / 35 / 48): its key frame's step is 0.25 / 0.23 / 0.21 / 0.16 of the other frames' (quantizer index
     10 / 19 / 39 / 80 against 60 / 100 / 140 / 192), and at crf 35 the key frame has half of all bytes. The AV1 bench has AV1_BENCH_KEYSTEPS for it. MEASURED (foreman_cif, 17 frames, files' tools, Velocity): a ratio of 0.25 makes OUR files 20.6 % LARGER at the same quality (+96.7 %
     against libaom instead of +65.3 %): the inter frames get only 3 to 5 % smaller and the clip 0.3 to 1.0 dB better, so they do not hold on to the key frame's quality. libaom's first inter frame at crf 35 takes
     674 bytes at 39.5 dB from a key frame of 45.2 dB; its GOLDEN (slot 0) stays the key frame for all 16 frames, no pairs, one interpolation filter a frame. Libaom itself, the same clip: one quantizer for all frames is 2.2 % BETTER than its fine key frame, nearly every tool off (no warped, global, overlap, rectangles, dual filter, 256 tiles, DCT
     alone, blocks from 8x8) only 14 % larger. So most of our gap is in the basics: our key frame by itself takes 30.7 % more bytes at the same quality (43 to 61 % more at one index, for 1 dB). SUSPECT:
     dead zones, lambdas and split prices were chosen on two clips that VP8 had coded before (no noise, coefficients on its grid): to be measured again on real clips (AV1_BENCH_SET sets any option by
     its name; first IntraDeadZone and IntraLambdaDivisor on key frames alone, AV1_BENCH_FRAMES=1). FOUND on the way: no intra block could be predicted from below left (angles past 180
     degrees, D203 and H_PRED with a positive delta), because the wave order never has the 16x16 position below left; libaom loses 21 % without directions at all. Written 2026-12-25 (`BelowLeft`, on; not
     compiled): they compete wherever the decoder has no such pixels by the coding order (it repeats the last one to the left) or they lie in the position to the left. Left out are 5 of a superblock's 16
     positions, for 16x16 blocks and the lower left 8x8 block; those would need another wave order: with
     below left as a dependency a tile of 4x4 superblocks takes 86 waves instead of 46 (2x2: 38 instead of 22), so about twice the launches; only if the measurement says that these directions are worth much.
     KEY FRAMES at one quantizer against libaom's: foreman +30.7, mobile +12.2, news +20.5 %. libaom with about our tools alone (_runs/aomladder/keyours.py: squares of 4 to 16, the mode's own
     transform type, no trellis, tiles of 256) loses 11.3 / 6.9 / 11.6; of these the tiles are 3.4 / 0.9 / 3.3, trellis 2.5 / 1.9 / 2.5, rectangles 2.5 / 1.4 / 2.5, the choice of types 0.8 / 0.8 / 1.6. The rest
     is how we choose: intra blocks round to nearest and code every level that is left, libaom has a dead zone of 80 / 48 and drops what is not worth its bits. Written 2026-12-25 (`IntraTrim` for AVIF's stills, `InterTrim` for films): a level stays only where it is worth its bits, and the last diagonal is chosen by the same sum (Av1InterEncodeKernels.Trim); measured with IntraLambdaDivisors of 10 to 24 on key frames: 16 to 24 are alike, 12 and 10 behind (libaom's is about 10).
     FILMS of 17 frames at one quantizer (_runs/aomladder/filmours.py): libaom with about our tools alone loses 21.8 % on foreman and 13.8 on news against itself (each tool back alone wins 2 to 6 points,
     transform types most); ours is about 65 % larger on foreman, so inter frames lose more by how we choose than by what we lack. Bench_Av1InterFrameEncoder_FrameByFrameFromLibaomsKeyFrame counts both encoders' blocks
     and our bytes; what it shows decides what is changed first.
     Written 2026-12-25 (`VectorPrices`, files have it): after the search every block weighs its vector against those of its real stack and zero, by its residual's error and price and the vector's own symbols
     (Av1VectorChoiceKernels). TO DO in the same way, if it wins: inter against intra (today differences of the source and one price for every vector).
     Measured the same night, foreman's frames 1 to 3 at quantizer 140 from libaom's pictures (`_runs/aomladder/sim3.py`, `look2.py`): with blocks of 16x16 alone libaom has 749 B and 39.05 dB, ours 844 B and 38.30; it
     codes 512 levels in 96 of 396 blocks, 25 of 86 read ones with transforms of 8x8 in a block of 16x16, and only 58 % of the blocks without levels have the vector of the least error. In a simulation one block or
     four of 8x8 by error and bits takes 27 to 40 % of the luma levels' bits away at the same quality; our choice by differences took none (843 B against 844). Transforms of 8x8 and 4x4 in a block: 10 to 20 % without
     such a choice, 2 to 5 % with it.
     Written (`ShapePrices`, files have it): Av1BlockShapeKernels tries one block, four, and with RectangularBlocks two across or tall, with prediction, transform, quantizer and the symbols' prices.
     libaom's films without them (`sizes.py`, 17 frames, foreman / news): squares of 16 alone +20.8 / +15.8 %, squares of 8 and 16 +6.1 / +3.1 %, all squares +3.8 / +3.8 %, nothing over 16 +2.3 / -0.5 %: the 8x8 blocks are
     what counts, larger ones hardly.
     TX_MODE_SELECT for inter blocks is `SplitTransforms` (files have it). TO DO: the fitted prices of Trim for blocks with few
     levels (an empty 16x16 costs 7 bits there, in a film less than one).
     An older reference that stays the key frame (AV1_BENCH_OLDER=9999/0.5) with the fine key frame: +67.3 % against libaom instead of +96.7. The ratio waits until that is understood:
     `Bench_Av1InterFrameEncoder_FrameByFrameFromLibaomsKeyFrame` starts both encoders from libaom's key frame.
     libvpx, the same clip: VP9's key frame has exactly 0.25 of the step at every crf, its golden frames (the 8th, 10th, 16th) 0.50; VP8's golden frame, every 7th as ours, has quantizer index 8 to 14 where
     the frames around it have 19 to 88 (1 Mbit/s). Ours gave golden frames no finer step: `GoldenStepRatio` (1), in the crf bench as `4/2`. The bitrate modes have 1.25 for key frames
     (`RateKeyStepRatio`). To decide by the benches: all three ratios. `KeyBytesAt` (scene cuts) took the key frame's bytes to fall by step^-1.2; ours fall by step^-0.8 (four clips,
     0.52 to 1.02), so that four times the step made it 1.7 times too few and more frames count as cuts: 0.8 since 2026-12-25. The rate control still has one exponent for both kinds.
5. **VP9 profiles 1..3 encoding** (4:4:4, 10 / 12-bit: the decoder's IVp9Bits split shows the way).

Each step gets its own section with checkboxes when it starts.

## Step 1: AV1 inter frames (started 2026-12-15)
The keyframe encoder (Av1FrameSequentialEncodeKernel: one thread per tile, 16x16 blocks, DC_PRED, TX_MODE_LARGEST,
reduced_tx_set, disable_cdf_update = 1, default CDFs) stays the template. The decoder (Av1ParseKernels, Av1MvRef,
Av1InterPred) already computes every context and prediction an inter frame needs: the encoder keeps a mode-info grid in
the DECODER's layout (Av1Mi) as it codes, and calls the decoder's own helpers for contexts (skip, is_inter, reference
counts, Av1MvRef.Find's mode context and stack) and for prediction, so encoder and decoder cannot disagree.
Frame header choices for the first milestones: error_resilient_mode = 1 (primary_ref_frame NONE: default CDFs, no
ref-frame MVs, no warped motion), disable_cdf_update = 1, refresh_frame_flags = 0x01, every ref_frame_idx = slot 0,
allow_high_precision_mv = 0, interpolation_filter EIGHTTAP not switchable, is_motion_mode_switchable = 0,
reference_select = 0, every global motion type IDENTITY.
- [x] M1 an inter frame of 16x16 GLOBALMV skip blocks (the previous frame copied): the inter header writer, is_inter /
      single_ref (LAST) / inter mode (newmv flag 1, zeromv flag 0) symbols with the decoder's contexts, the mi grid.
      Done = Av1DecoderGpu and aomdec decode key + inter frames to the same pictures (the inter frame == the key frame).
      DONE 2026-12-15 (Av1InterEncodeKernels, Av1InterFrameEncoderGpu; internal): 12 sizes / quantizers from 1x1 to 832x480,
      key + 3 inter frames each: our decoder on CUDA and Velocity, and ffmpeg 8.1 (instead of aomdec), decode every picture
      to the key frame's reconstruction. The whole mode-info grid is written first, then each 16x16 slot is coded in
      parallel with contexts from the decoder's helpers.
- [x] M2 NEWMV with full-pel motion from a motion search (Vp9MotionSearchKernels' pyramid), drl, MV coding
      (joint / class / bits, and the fraction symbols with whatever value a whole-pel difference gives: read_mv_component
      is the spec to invert), inter prediction = the decoder's Av1InterPred on the encoder's reconstruction.
      DONE 2026-12-16: the VP9 encoder's pyramid search runs unchanged (same units, packing and 16x16 grid); the reconstruction
      is the decoder's InterPredKernel on the encoder's mode info, frame meta and reference. A picture panning by (5, -3)
      pixels (half-pixel chroma), 12 sizes / quantizers, key + 4 frames: our decoder on CUDA, OpenCL, Velocity, CPU, WebGPU
      and Wasm, and ffmpeg 8.1, give the encoder's reconstruction; 1557 of 1560 blocks of 832x480 get the pan's vector.
- [x] M3 the residual: forward transform + quantization of (source - prediction), inter tx size (TX_MODE_LARGEST),
      the inter coefficient path and tx type set, reconstruction = prediction + inverse transform (shared kernels).
      DONE 2026-12-16: CodeResidual (transform, quantizer, reconstruction) is shared with the key frame encoder; every 16x16
      position codes its residual in parallel, then the skip flags, then the symbols. The panning picture, 12 sizes /
      quantizers: every frame is as near to its source as the key frame (832x480 q200: luma MAE 8.95, key frame 9.04) at
      21 - 23 KB a frame (key frame 37.6 KB); our decoder on 6 backends and ffmpeg 8.1 give the encoder's reconstruction.
- [x] M4a sub-pel MVs (EIGHTTAP, quarter pixels) and NEARESTMV / NEARMV.
      DONE 2026-12-16: half, then quarter pixels, scored on the decoder's own prediction, then four merge passes with the
      vectors of the positions 4, 2, 1 and 1 away (a search that settled on a false match in a repeating texture takes a right
      neighbour's vector). Each block's mode comes from the decoder's MV stack in one parallel pass: the stack's vectors do not
      depend on modes. A smooth picture panning by (2.25, -1.5) pixels, 352x288 at q60: 395 of 396 blocks exact, 3 frames
      8.8 KB, 20.4 KB with whole pixels, at a lower error; 6 backends and ffmpeg 8.1 agree.
- [x] M4b a key frame interval; the VideoFileEncoderGpu AV1 path writes inter frames.
      DONE 2026-12-16: a key frame every KeyFrameInterval frames and where an inter frame would be larger than the last key
      frame; the file's level covers its longest inter frame.
- [x] M4c intra blocks in inter frames.
      DONE 2026-12-17: per 16x16 position, DC of the source's neighbours against the refined vector's cost; the intra blocks are
      reconstructed after the inter blocks, diagonal by diagonal. More than half of the positions intra: a key frame.
- [x] M5 loop filter in inter frames.
      DONE 2026-12-17: the decoder's Av1Deblock on the reconstruction; levels by squared error among 0 and 1, 2, 4, 8 times
      libaom's guess from the quantizer, luma and chroma each.
- [x] M5b the loop filter in key frames.
      DONE 2026-12-17: Av1KeyframeEncoderGpu.LoopFilter (an option, the CPU reference encoder stays unfiltered), on in
      VideoFileEncoderGpu; single frames only, not the batch entry points.
- [ ] M6 CDEF (the decoder's kernel; strengths per frame by squared error), then Av1 intra modes beyond DC.
      CDEF DONE 2026-12-18 (intra modes beyond DC still open): an option on both encoders (Av1KeyframeEncoderGpu.Cdef, Av1InterFrameEncoderGpu.Cdef; off: the bytes
      of before). On: the sequence header's enable_cdef, and each frame header codes libaom's damping (3 + qindex / 64) and one
      strength set (cdef_bits 0: no cdef_idx in the tiles). After the loop filter, each 64x64 unit gets the strength index the
      decoder's parse would give it (0 if a block of it is not skipped, else -1; key frame blocks all code skip = 0), then
      Av1CdefGpu runs the decoder's Av1Cdef.CdefKernel on trial copies: 8 primary strengths without a secondary one, then 3
      secondary strengths on the best primary, luma and chroma picked apart from the same passes (2 reads a frame).
      On in VideoFileEncoderGpu. 354x290, 6 inter frames: q220 7830 -> 7292 B at luma MAE 4.105 -> 3.893, q140 9458 -> 9292 B at
      1.559 -> 1.538; key frames +2 B (headers) at a lower error; our decoder (CUDA, Velocity, WebGPU) and ffmpeg 8.1 give the
      encoder's reconstruction, also at fixed strong strengths, with 30 or 4 tiles and a still picture (units all skipped).
      Several sets (`CdefSets` 2, 4, 8; Av1CdefSearchKernels): WRITTEN 2026-12-24, not compiled, off everywhere until AV1_BENCH_CDEFSETS has shown what it is worth. The inter frame
      encoder only (key and inter frames; Av1KeyframeEncoderGpu has one set). It filters the whole frame 32 times to know every unit's errors: if the sets stay, one kernel that finds a
      block's direction once and sums all strengths' errors should replace that.
- [ ] M7 intra modes beyond DC (M7a - M7d done; M7e open).
  - [x] M7a intra blocks of inter frames, luma. DONE 2026-12-18: the intra decision estimates DC, V, H, D45 and D135 on the source;
        the residual pass then tries every mode but D203 on the decoder's own predictor (Av1IntraPred.Predict, one call site) and
        keeps the least SAD plus a mode cost; angle delta 0; the luma tx_type is coded with the mode's intra_ext_tx row
        (Av1KeyframeConstantsGpu.IntraExtTxCdfModesOffset; DC's row unchanged: key frames stay bit-exact). The intra waves are
        2 * row + column, so above right is ready whenever the decoder reads it; below left never is, hence no D203. A striped
        object appearing in a panning picture: 352x288 q60 11074 -> 10141 B (luma MAE 0.850 -> 0.830), q140 6320 -> 5753 B; our
        decoder (CUDA, WebGPU) and ffmpeg 8.1 give the encoder's reconstruction; red-checked.
  - [x] M7b chroma modes and the transform types of the modes. DONE 2026-12-18: the uv mode is chosen on U and V together; an intra
        block's luma type is the mode's default (av1 intra_mode_to_tx_type; coded with its symbol in the reduced set), chroma's what
        the decoder derives from the uv mode. Types other than DCT_DCT go through one path: Av1ForwardTypedGpu (any DCT / ADST
        pair, libaom's shifts), the shared quantizer, then the decoder's dequantization and Av1Itx.Inverse2d (its coefficient layout
        is the transpose of the encoder's order: column * size + row). The mode choice measures pixels inside the picture only.
        Striped object, 352x288: q60 9531 B (DC only 11074, M7a 10141) at luma MAE 0.840, q140 5378 B (6320). Our decoder (CUDA,
        WebGPU) and ffmpeg 8.1 agree; every ADST pair inverts its forward within 1 (Av1TypedTransforms test).
  - [x] M7c key frames with every mode. DONE 2026-12-20 (e3823c70, 7d42482a): from the INTER encoder
        (Av1InterFrameEncoderGpu.EncodeKeyFrameAsync: kf_y_mode with the above / left contexts, no is_inter, key framing), which
        VideoFileEncoderGpu now uses for AV1 key frames. First cut was WORSE than DC: the mode was chosen by the prediction's SAD,
        which picks predictions that leave many coefficients near the step (ablation test Diag_Av1InterFrameEncoder_KeyFrameAblation:
        DC-only reconstructs byte for byte as Av1KeyframeEncoderGpu). Now rate-distortion on the candidate's quantized transform
        (J = D + lambda R, lambda = qAc^2 / 32 from a sweep), luma tries the mode's type and DCT_DCT (coded tx_type).
  - [x] M7d angle deltas + the luma transform type search. DONE 2026-12-20 (4309098d; type search in e3823c70): every delta of
        the directional modes, luma and chroma, in the same search; angles past 180 degrees left out (below left is not
        reconstructed in wave order). Key frames vs DC-only, filters on: 352x288 q100 12809 B / MAE 1.039 (15279 / 1.070), q60
        striped 19276 / 0.784 (23003 / 0.805), 834x470 q100 53333 / 1.069 (63664 / 1.109). CUDA + WebGPU same bytes, ffmpeg agrees.
  - [x] M7e-1 CFL (chroma from luma). DONE 2026-12-22 (Anakin): the least-squares alpha and its two neighbours per plane, priced
        on their quantized transforms (3 transforms a plane; the full search would take 33, the difference is not measured).
        352x288 q60 off -> on: texture 45201 -> 30136 B, chroma MAE 1.767 -> 0.654; smooth 16180 -> 15242 B. Same lines on CUDA,
        WebGPU and Wasm; ffmpeg agrees (CUDA, Velocity). OpenCL on the RX 590: wrong, see the next entry.
  - [ ] AV1 on the RX 590's OpenCL is WRONG (found 2026-12-22, its first AV1 run on that GPU; also with SpawnDev.ILGPU 5.4.93, so older
        than CFL and V4). The same wrong bytes every run. Decoder: inter frames (8 and 10 bits; the finer the quantizer the more files);
        parser, inverse transform and intra frames are right by their stage tests. Encoder: every failure of the CFL test has CFL on.
        Cause not found; no workaround. VP8 is right on the same card.
  - [~] M7e-2 filter intra and the intra edge filter. WRITTEN 2026-12-23 (7e0c2efa, e33178b3), to be measured: `FilterIntra`,
        `IntraEdgeFilter` on the inter encoder, five more luma candidates in IntraPlane; a tool stays on in files only if it pays.
        The decoder's filter intra moved out of its "rare tools" parser, so our own files do not need the largest one.
  - [~] M7e-3 partitions. The mode info tells each block's size (2026-12-23): contexts no longer follow from the position.
        a. 8x8 blocks with vectors of their own in inter frames (`SmallBlocks`, off until measured): each 8x8 unit refines from the vectors around;
           a position splits where that is closer by `SplitSteps` AC steps. Right on Velocity: same bytes with it off; moving squares -4 to -20 %.
        b. intra positions as four 8x8 blocks, by the same rate-distortion cost as the modes (key frames too). Right on Velocity 2026-12-23, moving squares, off -> on: key frames 352x288 q60 24594 -> 22597 B (luma MAE 1.017 -> 0.893), q140 13452 -> 13224 (2.479 -> 2.134), 834x470 q100 73022 -> 69655 (1.463 -> 1.298); inter frames with a and b -9 to -22 % B. Costs a second mode search a position.
        c. 32x32 and 64x64 blocks where all four parts have one vector and no coefficients (no larger transform needed; `LargeBlocks`: right on Velocity 2026-12-23, a repeated frame -20 to -26 % B); then with TX_32X32 / TX_64X64.
           The second (`LargeTransforms`, Av1LargeTransformKernels; right on Velocity 2026-12-23, but 2 to 6 % MORE bytes: a rule of 4 + 2 log2 bits a level had no
           price for zeros. Since then the real symbols' prices with the frame's starting probabilities, for these and for `DropLambdaDivisor` (Av1DropKernels).
           Velocity, moving squares, 352x288 q60 / q140 / 834x470 q100: dropping by real prices takes 6033 -> 4724, 2902 -> 2326, 14428 -> 10635 B at 3 % more
           luma error; large transforms on top of it -1.3, +0.6, -2.6 % (same luma error to 0.3 % more), since a block's other symbols have
           real prices and its gain is measured on what a decoder shows, as its quarters' (it is the frame's exactly). The +0.6 % buys squared error for more than
           its bits. Left: coefficients cost about 8 bits a block more than said, their probabilities adapt; real video decides whether that matters): after the inter residual pass, before the intra blocks, a
           block replaces its four quarters where its transforms are worth more for their bits. Forward: a plain DCT sum with a cosine table (small shader);
           inverse: the decoder's kernel. Its symbols are shared out over its slots. Key frames' intra blocks stay at 16x16 and below.
           Moving clips hardly merged: a still background keeps a few +-1 coefficients. So `DropLambdaDivisor`: an inter transform block
           without coefficients where they lower the error by less than their bits are worth. On Velocity, a still background with moving squares, 0 -> 16:
           352x288 q60 7494 -> 4457 B (luma MAE 0.758 -> 0.751), q140 3582 -> 2733 (1.643 -> 1.696), 834x470 q100 21360 -> 14761 (1.053 -> 1.084); large
           blocks then another -2 to -3 %. The bench on real video decides the divisor. Also written, not built: a dead zone in the quantizer
           (`InterDeadZone`, `IntraDeadZone`; round to nearest so far), which took a third off VP9's inter frames.
        d. rectangular blocks; 4x4 transforms and blocks below 8x8.
  - [ ] M7e-4 palette: written 2026-12-23 (`Palette`, Av1PaletteKernels), right on Velocity (ffmpeg decodes the same; a screen's key frame 69752 -> 20519 B, luma MAE 1.10 -> 0.15; smooth
        frames +1 to +15 B). Two to eight colours for luma and for chroma of 16x16 and 8x8 intra blocks, chosen by
        k-means and real prices before the intra waves, coded with the neighbours' colours. Off until the bench says what its flag costs on camera pictures.
        Open: the choice does not know which colours the neighbours have (each saves up to 8 bits); whether an inter frame's block becomes intra does not ask palettes;
        rectangular and larger blocks; copying from the same frame (intrabc), the other screen content tool: worth nothing on two real
        screen pictures (a page of GitHub, source code; libaom with tune-content=screen, crf 12 to 48: +0.0 % without it), where palettes are worth 24 and 33 % and tiles of 256 cost 2.4 and 2.7 % (2026-12-25,
        _runs/screen/bc.py). So it comes last, for completeness.
  - [ ] Real prices for the intra modes (`IntraPrices`), written 2026-12-23, right on Velocity (two real clips with 8x8 blocks: 9.0 and 5.4 % fewer bytes than without either, 8.6 and 4.0 %
        with 8x8 blocks alone; a key frame 8.8 and 4.0 % against 5.9 and -1.4 %): every mode but DC counted as 2 bits, an angle as 1. By the default
        probabilities a key frame's mode costs 0.7 to 8.9 bits (its neighbours decide), an angle 1.1 to 4.5, chroma's vertical mode after luma's 1.1. Off until measured.
        Coefficients too: 4 + 2 log2 bits a level is off by 36 bits a block (standard deviation) against the default probabilities; five numbers a block size
        (empty block, base, level, log2, last diagonal) by 10. Offline on three pictures (open loop, luma), the choice of 16x16 or four 8x8 loses 0.7 % of
        D + lambda R instead of 2.8 %, 8x8 or four 4x4 0.5 % instead of 3.4 %; modes alone gain only 0.1 to 0.4 %. The lambda that fits a single block's real bits is q^2 / 11; for a clip / 32 stays best (measured), since later frames inherit a block's error.
        Open: chroma has luma's numbers; adapted probabilities; the split is a flat 12 bits (3 to 12 made no difference offline).
  - [~] M7f tiles cost bytes: files had tiles of one superblock (30 at 352x288), for the symbol coder's speed. Each has a size field and probabilities of its
        own that start over. Since 2026-12-23 (right on Velocity: 2 B less a tile, a repeated 352x288 frame 197 -> 88 B) the field has the bytes the largest tile needs instead of 4 (Av1ObuAssembleKernel), and the
        frame keeps the largest tile's probabilities instead of the first's (context_update_tile_id, as libaom). A repeated 352x288 frame takes
        197 B, 116 of them sizes. MEASURED (Velocity, "with 8x8 blocks", clips 015 / 1410, against libaom): side 1 +68.3 / +37.6, 2 +62.6 / +29.4, 4 +59.6 / +24.4,
        one tile +58.1 / +22.8. Files take 4 (`VideoFileEncoderGpu.Av1TileSuperblocks`): most of the gain, and by the range coder's 0.1 ms per 16x16 position (RTX 4070, key
        frame, fixed probabilities) about 26 ms a tile of a key frame. Open: time a frame on CUDA and WebGPU at 1 / 4 / one tile, the longest launch (64 positions at most).
        Speed later, if one tile is wanted: the adaptation can leave the tile's one thread. A CDF's values depend only on the symbols coded with it, so per wave the symbols
        are sorted by CDF (counts per position and CDF, prefix sums, scatter), a thread per CDF adapts along its own symbols and leaves each its two values, and the
        tile's thread runs the range coder alone, as with fixed probabilities. The longest CDF's symbols then bound the adaptation, not the tile's.
  - [~] M7g the vector stack's other entries (right on Velocity 2026-12-23; 7 B of 4859 on a clip of few vectors, the third entry never taken): NEWMV against one of three, NEARMV one of three (ref_mv_idx, drl_mode), and the mode by
        what its symbols cost with the frame's starting probabilities, not by a fixed order (`EveryPredictor`, on; the bench can turn it off).
- [~] M8 loop restoration. WRITTEN 2026-12-23 (c4299806), to be measured: Av1RestorationGpu + Av1RestorationEncodeKernels. Units of 128
      (256 above 640x480; chroma half). Wiener: alternating least squares, vertical and horizontal taps, two rounds, in integers.
      Self-guided: seven of the sixteen parameter sets, both weights by least squares. Each unit's two filters are really applied with
      the decoder's LrKernel; none / Wiener / self-guided by error + lambda * bits. The units' records and what each is coded against
      (the last unit with that filter in the tile) lie behind the frame's constants, the superblocks code them in parallel.
      Units of 64 pixels (`RestorationUnitSize`) and all sixteen sets (`EveryRestorationSet`): right on Velocity 2026-12-23 (ffmpeg
      too), the bench has both. On the test clips they take more bytes than the default in all nine larger frames, at less error in four: off until real video says otherwise.
      Open: the bits by the real CDFs.
- [~] M9 adapting probabilities. WRITTEN 2026-12-23 (75e0e759), to be measured: disable_cdf_update = 0. The symbol pass stays parallel: its
      entries name the CDF (offset in Av1ContextLayout, symbol, size) and the tile's range coder, serial anyway, looks it up and
      adapts it as Av1SymbolGpu.ReadSymbol does. Splits at the picture's edge gather their two-symbol CDF from the adapted partition
      CDF there. Inter frames: error_resilient_mode 0, primary_ref_frame = LAST's slot, which keeps the CDFs of tile 0
      (context_update_tile_id 0) with their counters reset. Open: the mode decision's prices still are the default CDFs'.
- [~] Defaults of AV1 files (`VideoFileEncoderGpu.NewAv1Encoder`), decided 2026-12-23 by the bench (Velocity, clips 015 / 1410, 8 frames, bytes at equal PSNR against the five filters and
      tools files had before): 8x8 blocks -8.6 / -4.0 %, with large blocks -8.9 / -4.1, with large transforms -9.6 / -4.9, real prices and palettes on top (see M7e-4). Without CDEF +5.3 / +6.2,
      restoration +5.0 / +2.8, adapting probabilities +3.3 / +2.0, edge filter +0.8 / +0.1, filter intra +0.5 / +0.1. Restoration units of 64 +0.7 / +0.2 and all sixteen sets +0.2 / -0.1: off.
      The quantizer's dead zone, inter blocks (8x8 and large blocks, round to nearest -8.9 / -4.1): 86 / 42 -11.8 / -10.6, 100 / 48 -11.4 / -10.9 (taken), 116 / 48 -8.2 / -9.5.
      Intra blocks keep round to nearest: 80 / 50 -8.1 / -3.5, 100 / 48 -6.1 / -0.3 (the key frame alone loses 2 to 9 points). Against libaom then +59.9 / +26.1 %.
      `DropLambdaDivisor` instead of the dead zone (same comparison): 8 -11.1 / -7.3, 12 -13.4 / -9.5, 16 -14.3 / -9.8, 32 -13.0 / -9.0. Both together, with the files' tools and 1x1 tiles (AV1_BENCH_FILES, run 5;
      dead zone / divisor): 64/64/0 -9.9 / -5.9, 100/48/0 -12.5 / -12.7, 64/64/16 -14.4 / -10.8, 86/42/16 -14.9 / -14.2, 100/48/16 -13.2 / -13.6, **80/48/16 -16.9 / -14.0 (taken;
      +52.4 / +22.2 against libaom, before the larger tiles)**.
      Open: that, and Chrome's pipeline build time with all of them on.
- [~] M10 inter tools the frame header still leaves off (2026-12-23; files are 36 to 68 % larger than libaom's at equal PSNR, one pass, no frames ahead, clips 1410 and 015, 8 frames).
      First what M7f's tiles are worth (bench runs with AV1_BENCH_TILE 2, 4, 16), then in this order, each measured by the bench before the next:
      a. DONE 2026-12-24: 1/8 pixel vectors (allow_high_precision_mv, `HighPrecisionVectors`, below quantizer index 128 as libaom): one more RefineKernel step, the hp bit in
         the vector's symbols. On in files. BD-rate against libaom, four clips of 8 frames (foreman, mobile, news, bbb): without +26.6 / +25.7 / +10.1 / +21.8 %, eighths alone
         +25.4 / +21.4 / +8.5 / +21.6, block filters alone +26.7 / +23.8 / +9.7 / +21.5, **both +25.5 / +18.9 / +8.5 / +21.3 (taken)**; a frame takes 1.07 to 1.22 times as long at q 100 and 140.
      b. DONE 2026-12-24, on in files (numbers above): the interpolation filter of each block (`InterpolationFilters`: the difference to the source of all planes and the symbol's price, three passes over the
         neighbours' choices), in the header where the whole frame has one; `FrameFilter` for tests, bilinear too. Open: a filter for each direction (enable_dual_filter); `FilterCostDivisor` is 32 (2026-12-24: BD-rate against libaom over foreman, mobile, news and bbb +18.55 % with 16, +18.25 % with 32, 64 and 128).
      c. DECODES RIGHT 2026-12-24 (Velocity, our decoder and ffmpeg's, every format and lossless), not measured on real clips, off in files: a second reference (`OlderReference`: the key frame, then every eighth inter frame, as GOLDEN_FRAME in slot 1), then two at once
         (`CompoundPrediction`: the mean of LAST and GOLDEN, reference_select). Bench: AV1_BENCH_OLDER.
         LOSSLESS frames (part 143, WRITTEN, not measured): the searches weigh absolute differences against prices in steps of the quantizer, and that step is all but 0 there, so vectors counted as
         free: on a noisy pan pairs made lossless frames 0.3 % LARGER. A difference of d a pixel takes about log2(d) bits, so a bit is worth 0.69 d of difference; d now comes from the picture's noise
         (`LosslessNoiseStep`; 0: as before; `Bench_Av1InterFrameEncoder_LosslessAgainstLibaom` has both).
      d. The first two DECODE RIGHT (Velocity, as c), the third is under test; not measured on real clips, off in files: all sixteen transform types of inter blocks (`TransformTypes`, reduced_tx_set 0; AV1_BENCH_TYPES), inter blocks of 16x8 and 8x16
         (`RectangularBlocks`; AV1_BENCH_HALVES), overlapped blocks (`OverlappedBlocks`, OBMC; AV1_BENCH_OVERLAP). Open: 32x16, 16x32 and the narrow shapes; warped motion (a block's model
         comes from its neighbours' vectors AND sizes, so no neighbour may be merged after the choice; a warped block codes no filter).
      STATE 2026-12-25 (line 8a341229): c, d and the vectors of earlier frames are measured and ON in files (`ToolPrices`: every tool is tried and priced with real levels), but for warps, overlaps and
      pairs, which are worth nothing without hidden frames (foreman/news +26.6/+12.7 % against +26.8/+12.4 %). Key frames: trimmed levels with lambda 16 (-6.5/-5.4/-6.8/-6.9 % on four stills), and
      half the step of the frames after them (`KeyFiner`; with 0.35 of it files grow again). Files against libaom without frames ahead, foreman/news/mobile/bbb: **+20.3/+5.1/+9.5/+12.1 %**
      (1.1.21: +67.6/+38.0/+48.1/+30.5). Still open: 32x16, 16x32 and the narrow shapes, inter-intra, global motion, blocks over 16x16 split in transforms.
- [~] M12 choices by transformed differences (written 2026-12-24, compiled and decoding right since, off in files: `TransformedCosts`, `TransformedSteps`; AV1_BENCH_TRANSFORMED). Vectors, references, pairs, block
      shapes and intra blocks were chosen by the sum of the pixels' differences. An 8x8 Hadamard transform of them says better what the residual will cost: a gentle slope is cheap to code, noise is not. Scaled
      so that noise has the same sum either way, so the prices of bits keep their meaning. Open: the overlap's and the interpolation filter's choices, which still go by the pixels; the full-pixel search.
- [x] M13 every transform type for intra blocks (2026-12-25: ON in files and stills, part of M10's numbers: `IntraTypes`; AV1_BENCH_INTRATYPES=1). The mode is chosen as before, with its own type or the
      DCT; then the choice, a palette too, tries every type of its set: five (none at all among them), or V_DCT and H_DCT as well for 8x8 and 4x4 blocks where the frame has every type (with
      `TransformTypes`, then key frames too). Open: the same for AVIF pictures, if it is worth its time; the type tried together with the mode, not after it.
- [~] M14 a filter for each direction (written 2026-12-24, decodes right on Velocity, +0.1 to -10.2 % bytes for the same quality on the test's pictures; films 0.2 %, ON in files since 2026-12-25: `DualFilters`; AV1_BENCH_DUAL=1). Every block's nine pairs are compared by the difference they leave and
      their two symbols' prices. It takes nine predictions of a block where the choice of one filter takes three.
- [~] M15 two references weighted by their distance (written 2026-12-24, decodes right, off in files like all pairs: `DistanceWeights`, `WeightSteps`; AV1_BENCH_WEIGHTS beside AV1_BENCH_AHEAD).
      The choice of pairs has both predictions of every sample anyway, so it adds up the weighted difference beside that of the mean: no prediction more. A weighted block cannot be
      said with skip_mode, which is why it has to be closer by a quarter of a step.
- [~] M11 frames coded ahead (design 2026-12-24; steps 1 to 4 WRITTEN the same day, not compiled or measured: `Av1FrameSlots`, `Av1FramesAhead`, `FramesAhead` / `CodeAhead` / `ShowAhead`,
      `VideoFileEncodeOptions.AltRefInterval` and `AltRefLevels`; bench AV1_BENCH_AHEAD, with AV1_BENCH_LAG for libaom's own). The largest gain still open: a later picture is coded first, at a finer quantizer and hidden, and those before it predict from both sides.
      What makes it cheap here: none of it needs order hints. Hidden frames (show_frame 0), show_existing_frame, seven reference names over eight slots and pairs of LAST with ALTREF are all
      there without them (the decoder then takes every sign bias as 0). A temporal unit holds the hidden frames and the shown one after them, so containers see one packet a picture,
      in order, and no file format changes (VP8's hidden frames needed WebM, because there each is a packet of its own).
      1. Slots. The bitstream's slots are the encoder's own: `_reference` has as many frames as references in use and one more, `_frame` is copied to the free one after coding, and
         ref_frame_idx / refresh_frame_flags name the slots as they lie. Taking a frame back is putting the old names back. This replaces M10 c's copy of the older frame behind the last one.
         A slot also keeps the probabilities its frame ended with (primary_ref_frame is LAST's place). With one reference all stays as it is, two buffers that swap: the same bytes as today.
      2. Syntax: single_ref_p1 / p2 for ALTREF_FRAME, comp_ref_type BIDIR with comp_ref / comp_bwdref (LAST, ALTREF); show_existing_frame for the hidden picture's turn. After it, the hidden
         picture is LAST for what follows: a name, no copy.
      3. The choice of each block: the search runs once per reference (as M10 c), then the best single one, then pairs of it with ALTREF.
      4. The order: `VideoFileEncodeOptions.AltRefInterval` (VP8 and VP9 have it, with its queue of pictures) = the group's length N: picture N hidden, then 1 to N - 1, then N shown. Then
         levels: the middle of each half hidden too. Quantizer by level, measured. A new scene inside a group ends it before that picture.
         As written: no key frame while a hidden frame waits (a flash inside a group is coded as intra blocks); the quantizer steps of each level are `Av1AheadSteps` / `Av1BetweenSteps`, all 1
         until measured. Open: the search in more than the nearest frame ahead; which frame the older reference should be when hidden ones are the best pictures; the level's header rate
         (MaxHeaderRate counts every show_existing_frame too: above 100 frames a second in small pictures a pyramid may need the next level).
      5. Order hints after that, for what only they allow. WRITTEN 2026-12-24, not compiled: `OrderHints` (on with frames ahead; 7 bits), the sign bias of ALTREF_FRAME (vectors predicted
         from the other direction are mirrored) and skip_mode (its two references are always the pairs' own two; AV1_BENCH_ORDERHINTS=0 is without). Open: the price of skip_mode where large
         blocks and coefficients are chosen; vectors of the reference frames (use_ref_frame_mvs: the decoder's projection on the encoder's side); distance weights (compound_idx), which a
         pyramid hardly needs, as its two distances are nearly always the same.
      6. The hidden picture filtered over its neighbours in time (libaom's and libvpx's do that): clean-room from the papers, or libaom's own (BSD 2-Clause).
         WRITTEN 2026-12-24, not compiled, off in files (`Av1SmoothingReach`, `SmoothingStrength`; AV1_BENCH_SMOOTH): Av1SmoothingKernels, our own design. The noise is estimated from the
         picture (Immerkaer 1996); every neighbour is moved by this encoder's own search and prediction and counts by how little it differs around a sample (Tukey's biweight). Open: the
         middle pictures of a pyramid; VP9 and VP8, which have hidden frames too but not this encoder's search.
      MEASURED 2026-12-25 (all decode right; off in files). libaom's own frames ahead (lag 19 against 0) are worth 15.1 % on foreman and 25.6 % on news (17 frames), 19.3 and 32.4 % (30 frames), with
      its quantizers for each level; with one quantizer 4.6 and 12.4 %. With only the tools we have, blocks up to 16x16: about 8 and 9 %. What carries it: its lambda by what later frames take from a
      block (TPL) and its filtered pictures; without both it LOSES 7.9 and 20.6 %, either one alone gives most of it back. A pyramid of one level costs 10 % against the full one.
      Ours: +6 to +9 % on foreman, -1 to +3 % on news, with any ladder: our hidden frames take 40 % more bytes than libaom's at the same quantizer, the frames between 560 to 860 bytes against 310 to
      530. Causes (Anakin's list, in work): skip_mode never proposed; pairs never take their neighbours' vectors; vectors chosen before the other tools; a block that starts on one reference is
      never asked again; shapes of pairs not by price; the older reference renewed by counting; the search range of 32 pixels also over 8 to 16 frames.
      Filtered KEY frames pay without any hidden ones: news at q 140, averaged with 4 later pictures at strength 1/2/4: -0.1/-1.6/-3.0 points; foreman at 2: -0.9 (`Av1KeySmoothingReach`).
      Judges as always: our decoder and ffmpeg against the reconstruction, every shown picture in its place, BD-rate against libaom with its own frames ahead (the bench now runs it without).

## Step 3: VP8 inter frames, intra modes, loop filter (designed 2026-12-20, during the 1.1.21 sweep)
The AV1 recipe: a new internal `Vp8InterFrameEncoderGpu` that keeps a decoder-layout state and calls the DECODER's own kernels
for everything a decoder recomputes, so the reconstruction is the decoder's by construction. Shared from the decoder
(Vp8FullKernels): `Vp8MbRecord` / `Vp8MvRecord` (24-byte macroblock record, 17 vectors), `Vp8FrameLayout` (256-aligned planes),
`Vp8FullInterKernel.InterPredictKernel` (per-pixel six-tap / bilinear prediction, the clamping rules), `Vp8FullReconKernel`
(inter pass: residual of inter macroblocks; intra pass: wavefront d = c + 2r), `Vp8FullLoopFilterKernel` (wavefront, the level
and delta rules), the near / nearest search of `Vp8FullModeKernel` (libvpx vp8_find_near_mvs: move it to a helper both call).
Lesson from AV1 M7c: every choice (mode, vector, intra mode) by rate-distortion on the QUANTIZED transform, never by the
prediction's SAD.
- [x] V1 inter frames, LAST reference, 16x16 modes. DONE 2026-12-21: V1a (03692115, 3ab26e25) Vp8NearMvs shared with the decoder,
      Vp8MvWriter, repeat frames; V1b (6257fd7f) the VP9 pyramid search on the macroblock grid + half / quarter pixels on the
      decoder's Sample, ZERO / NEAREST / NEAR / NEWMV; V1c (ed171a3e) the residual with the key encoder's transforms, tokens, the
      decoder's recon pass. Pan 352x288 q40: inter 1274 - 1691 B at MAE 1.77 (key 14058 at 2.05); decoders + ffmpeg == recon.
      Open in V1: choose NEAREST / NEAR / ZERO by rate-distortion (now only when the searched vector equals them), count-bindings. Motion search: the VP9 encoder's pyramid (16x16 grid = VP8 macroblocks),
      then quarter pixels scored on the decoder's prediction. Modes ZEROMV / NEARESTMV / NEARMV / NEWMV (mode contexts from the
      near-vector counts, vp8_mode_contexts). Residual: the key frame encoder's DCT / WHT (Y2) and quantizer; dequantized
      coefficients handed to the decoder's recon kernel. Entropy: inter frame header (refresh_last 1, golden / alt-ref kept,
      prob_intra / prob_last / prob_gf, no probability updates), per macroblock is_inter, ref frame, mode, the MV tree with the
      default MV probabilities; tokens as on key frames. Checked: Vp8DecoderGpu + ffmpeg (libvpx) == the encoder's
      reconstruction on every backend; a panning clip much smaller than key frames only.
      V1 first cut (read 2026-12-21): Vp8FullModeKernel.ModeKernel lines ~255-370 compute near_mvs / cnt from the above, left and
      above-left records BEFORE reading a bit (pure: recs + mvs + sign bias). Move that into a helper (struct: zero ctx cn0,
      after the merge / swap nearest ctx cn1 and near ctx cn2, the clamped nearest / near vectors, best = clamp(cn1 >= cn0 ?
      nearest : 0), split ctx) that the decoder and the encoder's mode kernel both call, so the two cannot disagree. The encoder
      writes bool(ModeContexts[cn0*4+0]) ZERO, [cn1*4+1] NEAREST, [cn2*4+2] NEAR, [split*4+3] 0 = NEWMV, then the MV as a
      difference to best (ReadMvComponent's inverse).
- [~] V2 intra modes. V2a DONE 2026-12-21 (c459322b): intra macroblocks in INTER frames, 16x16 DC / V / H / TM + chroma by RD
      against the inter cost, diagonal by diagonal on the decoder's predictors; a new vertically striped object 352x288: 2539 B
      vs 4296 inter-only. V2b DONE 2026-12-21 (554ac72e): B_PRED, each sub-block the best of the ten modes, reconstructed in
      order by the decoder's IdctAdd; a diagonal object 7986 vs 12258 B (16x16 only). Open: V2c key frames through this encoder
      (kf trees, B_PRED contexts), lambda sweep. Original note: 16x16 V / H / TM and B_PRED (the ten 4x4 modes, kf_bmode contexts on key frames, fixed vp8_bmode_prob in
      inter frames), chroma V / H / TM; key frames and intra macroblocks of inter frames; by RD.
- [~] V3 loop filter. INTER FRAMES DONE 2026-12-21 (fb726d8b): 10 candidate levels on a copy with the decoder's filter, least
      squared error chosen on the GPU and signalled; levels 28 - 63 chosen on the pan, MAE 1.77 -> 1.69. Open: key frames (the key
      encoder still signals 0), libvpx's ref / mode deltas, sharpness. Original note:
      level by squared error among candidates (as AV1 M5), sharpness 0, libvpx's default ref / mode deltas;
      the decoder's filter on the reconstruction (inter frames reference the FILTERED frame).
- [ ] V4a coefficient probability updates (design 2026-12-21, VP8 files are 64 % of key-only vs AV1's 36 %): make
      Vp8CoefBlockEncoderGpu.Encode generic over a sink struct (Bool(bit, probs, index)): the encoding sink writes, a counting sink
      tallies counts[index * 2 + bit], so one token walk serves both and they cannot drift. A stats kernel (one thread) walks every
      coded macroblock's tokens with the decoder's contexts, picks per node newp = 256 * c0 / (c0 + c1) where the bits saved exceed
      the update's cost (vp8_cost of the update flag at UpdateCoef + 8 bits), writes the frame's probabilities and flags into a
      TAIL of the tables buffer (FrameKernel is at 10 storage buffers and 15 kernel arguments: no new binding). FrameKernel writes
      the updates in the header and codes tokens with the frame's probabilities. refresh_entropy_probs = 1: the frame's
      probabilities persist to the next frame (the encoder keeps them in the tail); a key frame starts from the defaults.
      Lesson (2026-12-22): B_PRED was never chosen in inter frames once the probabilities adapt, because the decisions priced every
      block's tokens with context 0, which penalises sixteen DC-carrying blocks. The decision runs in wavefront order, so the
      neighbours' levels are final and every candidate gets the bitstream's own contexts (NeighbourContexts, TokenRate).
      Changed 2026-12-22: the counting runs a thread per macroblock (CountTokensKernel), the choice a thread per probability
      (ChooseProbsKernel); one thread over the whole frame, twice a frame, does not scale with the picture.
      Open: the estimate the decisions price tokens with is counted on the first inter pass, where every macroblock has a Y2 block, so
      block type 3 (B_PRED, SPLITMV) keeps the last frame's probabilities. Measure what better prices gain in the RD yardstick
      (decide twice, the second time on the first decision's counts: the upper bound), then fix the estimate or close this.
- [x] V4b inter modes by rate-distortion, then SPLITMV. DONE 2026-12-22 (tests: see V4e). The inter choice moves into the wavefront
      (before IntraKernel on each diagonal): neighbours are final there, so the near vectors, mode contexts,
      vector bits and token contexts are exact. Candidates: the searched vector, NEARESTMV, NEARMV, ZEROMV, then SPLITMV with the
      vectors of a parallel search (SplitSearchKernel: 8x8 quadrants from the surrounding macroblocks' vectors, then 4x4), settled
      partition by partition to LEFT / ABOVE / ZERO / NEW4X4. Each candidate is predicted by the decoder's own per-pixel rule
      (Vp8FullInterKernel.PredictPixel) and coded; least D + lambda R wins. The first partition's
      capacity grows to the worst case (it was 8 bytes a macroblock: B_PRED and SPLITMV can exceed it).
      Speed (2026-12-22): as one kernel with a thread per macroblock the choice took 2.2 of 3.3 s a frame on the RX 590 (352x288): a diagonal
      has at most 11 macroblocks there, so 11 threads each predicted up to twelve candidates pixel by pixel. Now four launches a
      diagonal: CandidateKernel (vectors and mode bits; settling a split stays serial, from differences the search measured), CodeCandidateKernel
      (a thread per 4x4 block of a candidate), PriceKernel (a thread per candidate), CommitKernel (the winner, a thread per block). The split
      search has a thread per block too. Verified 2026-12-22: the same numbers on CUDA and WebGPU. Next by the same measurement:
      IntraKernel (0.65 s of GPU time): a thread per macroblock coded 256 blocks one after another. Now IntraBlockKernel (a thread per
      block and mode), BPredKernel (a group per macroblock: the ten modes at once, two sub-blocks where the order allows it: 10
      steps), IntraPriceKernel (a thread per mode), IntraCommitKernel. Verified 2026-12-23: the same numbers as before on CUDA, WebGPU,
      Wasm and an RX 590's OpenCL. Time of the encoder's 10 tests: WebGPU 168 -> 128 s, CUDA 133 -> 111 s, RX 590 OpenCL most tests 20
      to 33 % less. Wasm got slower: 128 -> 145 s with one lane a group (180 s with 32), so the CPU backends and Wasm take one lane.
      Shader size (2026-12-22): FrameKernel called the bool encoder at about 100 places, each a copy in WebGPU: 63,000 lines, 39 s to
      generate on the RX 590's PC. HeaderKernel and ModesKernel (a thread per macroblock) now put the decisions into a list
      (Vp8DecisionList), FrameKernel writes them with one call.
      Launch length (2026-12-23): Windows resets a GPU after about 2 s in one submission. The serial kernels are resumable now, with their
      state in device buffers: TokenKernel (16 macroblocks a launch), FirstPartitionKernel (64 regions), FrameHeadKernel and
      CopyBytesKernel (they replace FrameKernel); the wave, search and filter passes go through a LaunchPacer. Test:
      Vp8InterFrameEncoder_LaunchSizes_WriteTheSameFrames (1, 7 and 1000 macroblocks a launch: the same bytes).
- [x] V4c golden / alt-ref references. DONE 2026-12-22 (tests: see V4e). Four frame slots (LAST, golden, alt-ref, the current frame); references move by
      slot, no copies. Golden = the key frame, then every GoldenInterval-th inter frame (7); the golden frame before
      it becomes alt-ref (refresh_golden 1, copy_to_alt 2; libvpx's order: the copy first, then the refresh). The motion search runs once
      per distinct reference; golden / alt-ref enter the RD choice (searched, nearest, zero vector) only where their search score beats
      LAST's. prob_last / prob_gf are counted from the frame. Test: two pictures taking turns. Not in it: a hidden alt-ref (needs lookahead),
      sign bias 1, SPLITMV on golden / alt-ref.
- [x] V4d segmentation. DONE 2026-12-22 (tests: see V4e). Vp8Segments: four quantizers and filter levels, relative or absolute, with the caller's
      map (region of interest) or a map by activity (adaptive quantization: log2 of the luma's deviation against the frame's mean). The
      record's Segment picks the quantizer, lambda and filter level in every kernel; the map sent last stays behind the records, so the
      frame kernel sends a map only when it changed. Off by default.
- [x] V4e token partitions. DONE 2026-12-22. 1, 2, 4 or 8, each written by its own thread (TokenKernel: the contexts come from the
      neighbours' final levels, so no partition waits for another). By default 1 under 640x480, 4 from there, 8 from 1280x720.
      Tests of V4a-V4e (2026-12-22): the 9 Vp8InterFrameEncoder tests, the vector writer and the file encoder give the same 32 result
      lines on CUDA, WebGPU, Wasm (RTX 4070), OpenCL and Velocity (RX 590's PC), and ffmpeg agrees; six deliberate breaks were all caught.
- [x] After V4: the options in VideoFileEncodeOptions (segments, partitions): DONE 2026-12-23, test VideoFileEncoder_Vp8_SegmentsAndTokenPartitions; probability updates for modes and vectors: DONE 2026-12-23 (ModesKernel's decisions name an adaptive
      probability's slot, CountModesKernel counts them, ModeProbsKernel updates, FirstPartitionKernel looks them up), test
      Vp8InterFrameEncoder_ModeAndVectorProbabilities_CodeLess: 0.8 - 1.5 % fewer bytes in inter frames whose tiles all get a new vector, at the same error.
      Loop filter settings (simple, sharpness, reference / mode deltas), quantizer deltas, versions 1-3: DONE 2026-12-23 (header bits and meta values:
      the trials and the reconstruction use the decoder's own filter; the bilinear filter is a second table of six taps, so decoder and encoder have one
      code path for both), test Vp8InterFrameEncoder_FilterAndQuantizerSettings_DecodeToTheEncodersReconstruction.
      The last options of the syntax: DONE 2026-12-23 (`Vp8FrameOptions`, `Vp8KeyFrameHeader`): sign biases, every refresh and copy of golden and alt-ref, a frame that does
      not become LAST, refresh_entropy_probs 0, hidden frames, SPLITMV on golden / alt-ref, scaling bits and colour space of a key frame; tests
      Vp8InterFrameEncoder_ReferenceChoices_DecodeToTheEncodersReconstruction (18 frames, each with its own choice), _KeyFrameHints_ChangeOnlyTheHeader. Files:
      `AltRefInterval` (VP9 has it too) codes a later picture ahead as a hidden frame (WebM, MKV), test VideoFileEncoder_Vp8_HiddenAltRefFrames: 4 to 9 % MORE bytes on a 26-frame clip at
      almost the same error, so off by default (libvpx filters several pictures into its hidden frame; not done here). The encoder can write every
      bitstream option of VP8 now. `Vp8FrameOptions` and `Vp8KeyFrameHeader` are internal: open is which of them a caller gets (key frame hints as file options), then the
      yardstick below and V4a's open point.
      Results the same on CUDA, OpenCL, WebGPU and Wasm (RTX 4070): 262 encoder and file tests, 2026-12-23.
- [ ] Rate-distortion yardstick: Bench_Vp8InterFrameEncoder_RateDistortionAgainstLibvpx (CODECS_BENCH=1): BD-rate against libvpx on two natural
      clips, per tool. Not measured yet; the lambda sweep on real content follows from it.
- [x] V5 `VideoFileEncoderGpu` Codec = Vp8. DONE 2026-12-21 (ee14da19): WebM / Matroska (V_VP8) and MP4 (vp08), key frame interval
      and scene cuts as AV1; the encoder takes accelerator views. 12 frames 352x288 q30: 67935 B vs 106760 key frames only (64 %: V4's
      probability updates / SPLITMV / golden should bring it toward AV1's ~36 %). V2c DONE too (1418a7b7): key frames from this
      encoder, every intra mode, -31 .. -44 % vs the DC-only key encoder at lower error.

# PLAN: the AV1 decoder (Av1DecoderGpu)

Goal (TJ 2026-12-14, 100% coverage): a real AV1 decoder on the accelerator that decodes any conforming AV1 stream bit-exact
with libaom, starting with every libaom test vector, then the full profile matrix. Consumer pull: Lore / SpawnGen wants
ComfyUI SaveVideo (AV1) files to load (WebMVideoLoaderGpu takes VP9 only today).

Today: `Av1KeyframeDecoderGpu` decodes raw tile bytes of OUR encoder only (fixed SPLIT-to-16x16 walker, multiples of 64, DC
only); References holds OBU / sequence-header parsing and a partial frame-header parser. Reusable GPU pieces: the Daala range
decoder (Av1RangeDecoderGpu), coefficient (txb) decode, inverse DCT / ADST / identity 4..16 (32 / 64 in References), scan
tables, default CDF tables for some syntax elements.

## Oracle

- **libaom v3.15.3** (BSD-2-Clause) source in `_ext/libaom` (shallow clone of the tag). Its test vectors: 242 files from
  `https://storage.googleapis.com/aom-test-data/` (list `test/test_vectors.cc` kAV1TestVectors), each with libaom's `.md5` of
  every output frame; 484 of 484 files SHA-1-checked against `test/test-data.sha1` (2026-12-14, 7.0 MB). Families: b8 and
  b10 quantizer 00..63 (128), b8-01-size 16..66 x 16..66 (100), allintra, cdfupdate, mv, mfmv, intra_only-intrabc-extreme-dv
  (1920x1080), svc L1T2 / L2T1 / L2T2 (tile groups, spatial layers), film_grain-50 (b8, b10), monochrome (b8, b10), and two
  MKV resize streams (sizeup / sizedown: reference scaling).
- **libaom_ref** (to build, like scripts/video/libvpx_ref): libaom's decoder as plain C (generic, no SIMD, single thread) with
  hooks dumping per-frame stage hashes: frame header fields, mode info grid, pre-filter reconstruction, post-deblock,
  post-CDEF, post-superres, post-restoration, output (pre / post film grain). A failing frame is then bisected to its stage.
- Later: the AV1 conformance (Argon-free) streams for profiles 1 / 2 (4:4:4, 4:2:2, 12-bit) and annex B.

## Architecture (the VP9 decoder's: Vp9DecodePipeline)

Host = coordinator: OBU framing, sequence header, uncompressed frame header, tile info and tile sizes (metadata) on the host;
everything that touches coefficients or pixels in kernels. Planes are 16-bit on the device (one code path for 8 / 10 / 12-bit;
8-bit output packed at the end). Tiles decode in parallel (one thread per tile for entropy decode, then wavefront recon).

## Phases (each lands with its libaom-vector gate, desktop + browser lanes)

1. **Bitstream front end (host):** OBU parser (all OBU types, extension headers, temporal / spatial layer selection like
   libaom's default operating point 0), sequence header (complete), uncompressed frame header (complete: frame size with
   refs, superres, render size, interpolation filter, reference selection, skip mode, global motion params, film grain
   params, segmentation, delta q / lf, quantizer matrices, loop filter, CDEF, loop restoration, tx mode, reduced tx set),
   tile info, frame reference bookkeeping (ref_frame_idx, order hints, refresh). Gate: every frame header of every vector
   equals libaom_ref's dump.
2. **Intra frames:** symbol decoder + every default CDF and CDF adaptation (per symbol, disable_cdf_update, the saved context of
   context_update_tile_id), partition (incl. 128x128 superblocks), mode info (all intra modes, angle deltas, CfL, palette with
   color cache, filter intra, intrabc, segmentation id prediction, delta q / lf, skip, tx size incl. var-tx for inter),
   coefficients (all tx sizes 4x4..64x64, all 16 tx types, reduced sets), dequant incl. quantizer matrices, inverse transforms
   (all sizes / types, lossless WHT), intra prediction (DC / directional with edge filter + upsampling / smooth / paeth / CfL /
   palette / filter intra), intrabc. Gate: allintra, quantizer-*, size-* key frames, intra_only-intrabc.
3. **In-loop filters:** deblocking (all filter lengths, per-segment / ref / mode deltas), CDEF, superres upscale, loop
   restoration (Wiener, self-guided, switchable, LR units across superres). Gate: every key frame of every vector.
4. **Inter frames:** reference MV stack (spatial + temporal, motion field projection = mfmv), skip mode, compound references,
   8-tap filters (regular / smooth / sharp, dual filter), scaled references (resize), compound modes (average, distance,
   wedge, difference-weighted), inter-intra (smooth + wedge), OBMC, warped motion (local + global), frame refs / order hints.
   Gate: every frame of every 8-bit vector.
5. **High bit depth + film grain + monochrome:** b10 vectors, film grain synthesis (applied to the output only), monochrome.
   Gate: all 242 libaom vectors + the 2 MKV resize streams.
6. **Profiles 1 / 2:** 4:4:4, 4:2:2, 12-bit (AV1 conformance streams). Then the public API everywhere: Av1DecoderGpu
   (managed / ArrayView / TypedArray, IVF / WebM / MP4 demux), WebMVideoLoaderGpu (AV1 WebM + MP4: ComfyUI SaveVideo files).

Speed follows correctness: per-tile entropy threads, wavefront recon, then the same profiling the VP9 decoder went through
(Plans/PLAN-VP9-Decoder-GPU-Speed.md).

## Status

- 2026-12-14: phase 1 front end done (Av1ObuParser, Av1FrameHeaderReader, Av1ReferenceState; e7a93cae). Gate 1 (sizes,
  counts, tiles) green. Gate 2 (every field vs libaom) ready: scripts/video/libaom_ref/av1hdr_dump.c (inspection callback,
  canonical line) + make_headers_tsv.py -> TestData/Av1Conformance/libaom_headers.tsv.gz + test
  Av1FrameHeader_EveryDecodedFrame_MatchesLibaom (C# side Av1HeaderLine). Needs the tool built + the TSV generated.
- Default entropy context: Av1DefaultContext.bin (libaom FRAME_CONTEXT, 4 q contexts) + Av1ContextLayout.g.cs (838fcd84).
- 2026-12-14: phase 2 done (4a12cc13, 98594b76, c8898f49): GPU intra parse (Av1ParseKernels: one thread per tile, one
  superblock row per launch) == libaom mode info on 279 intra frames; inverse transforms (Av1Itx1d.g.cs generated from
  av1_inv_txfm1d.c + Av1InverseTransforms.cs, no int64) == libaom on 3492 blocks (itx_dump.c).
- 2026-12-14: phase 3 done (641957eb): intra prediction, reconstruction, deblock, CDEF, LR, superres, film grain.
  Oracles: stage_hooks.patch (libaom: av1_ref_stage_hook after recon / deblock / CDEF / superres / LR) -> av1hdr_dump
  rec= lf= cdef= sr= lr= out=; 277 intra frames equal at every stage, 275 output pictures MD5-exact (film grain incl.),
  CUDA / OpenCL / Velocity / CPU. Not yet: intrabc (2 frames), superres on an actual frame (no intra vector uses it).

## Phase 4 plan (inter frames), in order, each gated against libaom before the next

- 4a Frame state on the device: the 8 reference slots (pixels, saved entropy contexts, segmentation map, per-8x8 motion
  field for mfmv, order hints / frame dims), frame-end CDF update (context_update_tile_id's adapted context, counters reset)
  and loading the primary_ref_frame's context; show_existing_frame output. Gate: key / intra-only frames that use a
  primary ref, and decode order across whole vectors (refresh bookkeeping) through the header oracle.
- 4b Inter mode info parse (decodemv.c read_inter_frame_mode_info + mvref_common.c ref MV stack: spatial + temporal,
  global MV candidates, skip mode, compound refs, read_mv, interp filters / dual filter, motion modes OBMC / warped (with
  warp sample selection), inter-intra, compound type, var-tx read_tx_size_vartx, inter tx sets, segment id prediction).
  Gate: av1hdr_dump's mi= hash extended with the inter fields (ref frames, MVs, modes) on every frame.
- 4c Motion field projection (av1_setup_motion_field) for use_ref_frame_mvs. Gate: 4b's hash on mfmv vectors.
- 4d Inter prediction (reconinter.c / convolve.c: 8-tap regular / smooth / sharp, scaled references, compound average /
  distance / wedge / difference-weighted, inter-intra, OBMC, warped local + global, intrabc). Gate: rec= on every frame.
- Progress 12-14: 4a contexts done (06d05cb4: primary-ref load, frame-end save, CdfCounters). Oracle mii= for 310 inter
  frames (504f31d8). Av1MvRef.cs = mvref_common.c port (stack, tpl, compound / single extras, gm MVs, mode ctx, drl ctx;
  compiles, untested). Mi stride 32 with inter fields; frame meta 368..447 inter slots. NEXT: Av1ParseKernels.Inter.cs
  (read_inter_frame_mode_info: segment pred / skip mode / is_inter / intra-in-inter / read_ref_frames + pred_common.c
  contexts / modes + drl / read_mv / inter-intra / motion mode (av1_findSamples count) / compound type / interp filter /
  var-tx + inter tx types + inter coefficient order), host fills the inter meta, seg map + tpl buffers per slot.
- Progress 12-14 (later): Av1ParseKernels.Inter.cs has ReadInterSegmentId (+ seg maps), ReadSkipMode, ReadIsInter,
  ReadInterBlock (refs, modes, drl, MVs, inter-intra, motion mode, compound, interp), ReadInterTxSize (var-tx + inter_tx_size
  + txfm ctx); DecodeTxBlock / ReadLumaTxTypeAndCoeffs / ExtTxSetType take `inter`. REMAINING for 4b: (1) DecodeInterCoeffs
  (decode_reconstruct_tx walk with an explicit stack, LTxWalk scratch reserved; chroma at max uv tx; calls DecodeTxBlock
  inter=true); (2) wire into DecodeBlock (inter frame: segment preskip/post via ReadInterSegmentId, skip mode, is_inter, intra
  blocks with y_mode_cdf[size_group], inter blocks via ReadInterBlock, mi writes of the inter fields + InterTxSize, inter tx
  size / coeffs branches; intra frames write SegMapAt); (3) host fills the inter frame meta (order hints, sign bias, GM params,
  skip mode refs, reference mode, interp filter, seq enables, RefScaled, seg map + tpl buffers per slot); (4) test: mii= vs
  libaom on inter frames (needs every prior frame decoded in order: slots).
- Progress 12-14 (evening): 4b + 4c DONE (f09c647a, 46fdde25, 5b344b67, bb4107ac). Av1Parse_AllFrames_ModeInfoMatchesLibaom:
  every frame of every vector parsed in decode order (contexts, segmentation maps, MV fields per slot; show-existing key
  frames) gives libaom's mode info: 277 intra + 310 of 310 inter frames (289 with temporal MVs); 2 intrabc frames wait for
  4d. 4c: per-frame MV field saved (CopyFrameMvs), av1_setup_motion_field's choice of projections on the host from slot
  metadata, ProjectMotionFieldKernel onto the tpl field (libaom mi_stride layout). Bugs found by a new symbol trace
  (av1hdr_dump AV1_SYM_TRACE via stage_hooks.patch's od_ec_trace_fp, against Av1SymbolGpu.Trace = true, a compile-time
  switch; compare with _runs-style script: first differing CDF read, named by its context offset): interp filter context
  offsets swapped, MV scan use_step_16 threshold, tx size context with inter neighbours.
- Progress 12-14 (night): 4d in progress (3ac93a45 + uncommitted). Av1InterPred.InterPredKernel, one thread per sample of
  every inter block (luma pass, then chroma): libaom convolve paths (copy / x / y / 2-D, single + compound CONV_BUF),
  scaled references, 4-tap filters, sub-8x8 chroma, compound average / distance / wedge / DIFFWTD, OBMC (neighbour
  predictions blended per sample in libaom's above-then-left order), warped motion (local model solved in the parse:
  Av1Warp.FindProjection; global model shear on the host; per-sample av1_warp_affine). Inter-intra: BlockPred records
  replayed by the recon pass (intra predictor in place, blended over the saved inter prediction). References: a pool of
  frames after all loop filters (one device copy per frame), slots point at entries. Test Av1Recon_AllFrames_MatchLibaom-
  Reconstruction (stage hashes + output MD5, AV1_REC_DUMP_DIR / av1hdr_dump AV1_REC_DUMP pixel dumps). Remaining: intrabc,
  show-existing outputs, the first mismatch (b10-24-monochrome frame 3: a skipped zero-MV LAST copy reads ~f1 - 1).
- 4e Filters on inter frames (deblock skip / var-tx / ref + mode deltas; CDEF / LR as is), then every output MD5 of every
  8-bit and 10-bit vector, then the public Av1DecoderGpu API (phase 6).

## Phase 2 design (intra frames on the GPU)

- **Context on the device**: one int (or ushort) buffer per saved context slot (8 refs + current + per-tile copies), libaom's
  FRAME_CONTEXT layout (Av1ContextLayout): inverse CDFs + the adaptation counter after each CDF. Frame start: copy the
  primary reference's saved context (load_cdfs) or the default for the frame's q context (init); coefficient CDFs from the
  default when primary_ref_frame = NONE (init_coeff_cdfs). Each tile starts from the frame's context; at frame end, if
  !disable_frame_end_update_cdf, the context of tile context_update_tile_id (counters reset) becomes the frame's
  (av1_reset_cdf_symbol_counters) and is saved to every refreshed slot.
- **Symbol reads**: Av1RangeDecoderGpu.DecodeCdfQ15 (= od_ec_decode_cdf_q15) + libaom update_cdf (rate 3 + (cnt > 15) +
  (cnt > 31) + min(floorlog2 N, 2); counter saturates at 32) unless disable_cdf_update; booleans as 2-symbol CDFs;
  literals via DecodeBoolQ15(128 << 7).
- **Parse kernel**: one thread per tile (tiles in parallel), libaom decode_partition order: partition (incl. 128x128, 4-way,
  ext partitions), intra_frame_mode_info (segment id with spatial prediction, cdef idx per 64x64, delta q / lf, skip,
  intrabc + dv via ndvc, y mode with above/left ctx, angle delta, uv mode + CfL alphas, palette sizes / colors (cache) /
  color index map in wavefront order, filter intra), tx size (+ var-tx for intra? intra uses tx_size depth), tx type per tx
  block (reduced sets), coefficients (txb: all_zero, eob pt/extra, base levels with libaom's level contexts, br, golomb,
  dc sign ctx, culLevel above/left contexts). Output: per-4x4 mode-info grid + per-tx-block coefficient runs. Chunked by
  superblock rows with state in buffers (like Vp9ParseKernels) so no launch runs long.
- **Recon**: per tx block in libaom order within a superblock wavefront (intra needs left / above / above-right / below-left
  availability exactly as libaom's has_top_right / has_bottom_left), 16-bit planes. Oracle per stage: libaom inspection
  (mode info JSON via inspect.exe) and pre-filter reconstruction hashes (extend av1hdr_dump's callback).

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

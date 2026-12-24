# PLAN - Image codecs in SpawnDev.Codecs

TJ directive 2026-10-22: "A full set of image codecs (encode/decode) needs to be in [SpawnDev.Codecs] also, not just
video." Consumers: SpawnGen (Lore, ComfyUI parity: PNG with text chunks, JPEG, WebP, later animated), everything that
today leans on a browser canvas or a native library.

## Scope (patent-clean only, same rule as video)

| Format | Decode | Encode | Notes |
|---|---|---|---|
| PNG / APNG | done (frames since 2026-12-23) | PNG encode (deflate compressor on the accelerator) | tEXt/iTXt/zTXt/eXIf metadata read + write; APNG frames |
| JPEG | baseline + extended sequential + progressive + lossless, Huffman and arithmetic, 8 / 12 (lossless 2 to 16) bits, all samplings, restart markers, Adobe CMYK/YCCK | the same (hierarchical and lossless-arithmetic files excepted) | EXIF orientation reported, optionally applied |
| WebP | VP8L lossless, VP8 lossy (+ALPH), VP8X container, animation | VP8L lossless, VP8 lossy (reuses `Vp8KeyframeEncoderGpu` bitstream) | EXIF/XMP/ICCP chunks |
| GIF | LZW, interlace, transparency, animation | LZW, palette quantization (on the accelerator), animation | |
| BMP | 1/4/8/16/24/32 bpp, RLE4/RLE8, bitfields | 24/32 bpp | |
| AVIF | `AvifDecoderGpu` (right on Velocity 2026-12-24, GPUs to come): stills, grids, layers, sequences, alpha, 8 to 12 bits, every chroma format; exact conversion | `AvifEncoderGpu` (right on Velocity 2026-12-24, GPUs to come): stills and animations, 4:2:0 or 4:0:0 with 8 bits, alpha, metadata | encoder: 4:4:4, 10 and 12 bits, lossless (all need the AV1 encoder), grids, bytes against libavif's |
| HEIC/HEIF (HEVC) | **out of scope** | **out of scope** | patent-encumbered, same as H.264/H.265 |

## The rules (non-negotiable; see AGENTS.md and this repo's CLAUDE.md)

1. **Host is a pure coordinator.** Every decoder/encoder stage that touches pixel or entropy data is an ILGPU kernel.
   The host may: allocate buffers, upload the source bytes (necessary I/O), dispatch kernels, read back **scalars and
   small metadata blocks** (<= a few hundred ints), build **tiny metadata blobs** (a PNG tEXt chunk, a JPEG header
   blob of < 1 KB), and read back the final output only into a caller-requested managed/JS sink.
2. **Bulk data never enters the .NET WASM heap in the browser.** JS typed arrays go to the accelerator with
   `IBrowserMemoryBuffer.CopyFromJS` (`DeviceTransfer.Upload(view, TypedArray)`) and come back as a `Uint8Array`
   (`DeviceTransfer.DownloadUint8ArrayAsync`).
3. **Three overloads per entry point**, all funnelling into the `ArrayView1D` one (see "API contract").
4. **Sequential entropy coding runs as ONE GPU thread** (or one per independent stream: restart intervals, tiles,
   frames). Still accelerator-resident. Correct first, then parallelize.
5. **Correct first time, then fast.** Every change has a unit test that can fail (red-check it: break the fix, watch the
   test fail by name, restore by inverse edit). Tests use REAL files with an INDEPENDENT oracle.
6. **No CPU fallback branches, no workarounds.** A library bug is fixed in the library (ILGPU codegen bugs go to Data).

## API contract

Namespace `SpawnDev.Codecs.Images.<Format>`, classes `<Format>DecoderGpu` / `<Format>EncoderGpu` (`IDisposable`,
constructed from an `Accelerator`, **not thread-safe**: one in-flight call per instance). Reference implementation:
`Images/Png/PngDecoderGpu.cs`.

```csharp
// ---- decode ----
Task<ImageInfo> ReadInfoAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength);     // header facts, no pixels
Task<ImageInfo> DecodeAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength,
                            ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8);
Task<ImageInfo> ReadInfoAsync(ReadOnlyMemory<byte> file);                                  // managed
Task<DecodedImage> DecodeAsync(ReadOnlyMemory<byte> file, PixelFormat format = PixelFormat.Rgba8);
[SupportedOSPlatform("browser")] Task<ImageInfo> ReadInfoAsync(TypedArray file);           // browser
[SupportedOSPlatform("browser")] Task<DecodedImageJS> DecodeAsync(TypedArray file, PixelFormat format = PixelFormat.Rgba8);

// ---- encode ----
static int GetMaxEncodedSize(int width, int height, <Format>EncodeOptions? options = null);
Task<int> EncodeAsync(ArrayView1D<byte, Stride1D.Dense> rgba, int width, int height,
                      ArrayView1D<byte, Stride1D.Dense> output, <Format>EncodeOptions? options = null);   // returns length
Task<byte[]> EncodeAsync(ReadOnlyMemory<byte> rgba, int width, int height, <Format>EncodeOptions? options = null);
[SupportedOSPlatform("browser")] Task<Uint8Array> EncodeAsync(TypedArray rgba, int width, int height, <Format>EncodeOptions? options = null);
```

* Pixels are tightly packed `PixelFormat.Rgba8` (straight alpha, rows top to bottom); `Rgba16` where the format has 16-bit.
* Errors: `ImageDecodeException(ImageFormat, reason)` with a SPECIFIC reason; never silently produce garbage.
* Decoders do not apply EXIF orientation unless an option says so; `ImageInfo.Orientation` reports it.
* Animation: `ImageInfo.FrameCount`; frame access API is designed once the first animated format lands (shared by
  APNG / GIF / WebP): until then `DecodeAsync` returns the default / first frame.

## Pipeline conventions (learned the hard way; see PngKernels.cs / InflateGpu.cs)

* Scalars and layout between kernels travel in ONE small `ArrayView<int>` "meta" block with named slot constants
  (`PngMeta`), so a kernel and the host cannot disagree about a slot.
* Host reads the meta block back after ONE `await SynchronizeAsync()` to learn sizes, then sizes the next buffers
  (`StageBuffer<T>` is grow-only, grown only at the start of a public call).
* Never dispose a device buffer a pending dispatch still reads: `await SynchronizeAsync()` first (browser backends).
* Kernel dialect rules that have bitten: no `out` parameters; no `a[i]++` on ArrayView elements (write `a[i] = a[i] + 1`);
  no `static readonly` tables in kernels (compute arithmetically, or upload a constant buffer once); loops that need an early
  exit use a flag in the body, not an early `return` from inside; compound short-circuit predicates in a branch condition
  are built into `bool` locals with `&` / `|` first (WGSL has dropped threads on inline `a && b`); struct state passed
  `ref` into static helpers is fine (`InflateState`, `Vp8BoolDecoderGpuState`); keep kernel parameter counts small by
  packing scalars into the meta block.
* **Loop and branch conditions are single `bool` locals.** A loop header with `&&` / `||` (`while (a && b)`) HUNG the WebGPU
  device (DXGI_ERROR_DEVICE_HUNG, and the hang poisons every later test in that Chrome) while CPU/CUDA/OpenCL passed. Write
  `bool go = (a) & (b); while (go) { ...; go = (a) & (b); }`. The same goes for compound `if` conditions (build a `bool` with
  `&` / `|` first). A kernel that passes the CPU lane has NOT been proven for WebGPU/Wasm: the coordinator runs those lanes.
* Use `DeviceTransfer` / `StageBuffer` / `PlanePadKernel`; do not write new host copy loops.

## Test conventions

* Fixtures: `SpawnDev.Codecs.Demo.Shared/TestData/<Format>/` (embedded resources, so desktop and browser lanes read the
  same bytes), generated by a checked-in script `scripts/images/make_<format>_fixtures.py`. Truth is derived from the
  source samples or from a reference decoder (libjpeg / libwebp / giflib through Pillow), **never from our own code**.
  Pillow + numpy live in a venv (`python -m venv`, `pip install pillow numpy`); run scripts as `python -I script.py`.
* Tests: `UnitTests/CodecsTestBase.<Format>*Tests.cs`; load every fixture, decode on the accelerator, compare to truth,
  collect ALL failures with the fixture name and the first differing byte before failing. Cover: the managed overload,
  the `ArrayView1D` overload into a caller buffer pre-filled with `0xAB`, error paths (bad signature, truncation,
  corruption) asserting the specific reason, and (browser lanes) the TypedArray overload.
* Run on the CPU backend while iterating: `scripts/dev/build-console.ps1` then `scripts/dev/run-desktop-tests.ps1 -Pattern X`.
  CUDA/OpenCL/WebGPU/WebGL/Wasm lanes (PlaywrightMultiTest) are run by the coordinator, one at a time, when the
  shared GPU is free.

## WebP lossless ENCODE: size parity with libwebp (2026-11-14)

Measured on SpawnGen's 25 LTX frames (512x352, q80; Pillow 13 / libwebp 1.6.0, method 4 = ComfyUI's default):
full-frame stills ours 3,124,892 B vs libwebp 2,957,198 (+5.7%); WebPAnimEncoder animation ours 3,540,954 vs 3,240,800
(+9.3%, Codecs 5901c0f). Speed is no longer the gap (0.20 s / 0.32 s per frame on the RTX 4070 vs libwebp's 5.9 s
clip). First target: the predictor-mode choice, which both paths share.

libwebp 1.6.0 at method 4 (src/enc/predictor_enc.c, BSD): predictor bits = min(7 - method, 5) = 3 (8x8 tiles, then
ClampBits), min_bits == max_bits (the multi-resolution search is method 5..6 only). Tiles in raster order; for each,
all 14 modes are scored on the tile's residuals (exact = 0: transparent pixels take their prediction inside the tile;
rows above / the left column / the top-right are the original picture) by
PredictionCostSpatialHistogram = sum over the 4 channels of PredictionCostBias(tile, 1, 0.94) (favours residuals near
0: -(c[0] + sum_{i=1..15} 0.94 * 0.6^(i-1) * (c[i] + c[256-i])) / 10 bits) + VP8LCombinedShannonEntropy(tile,
accumulated) (the entropy of the tile and of tile + all earlier tiles' chosen histograms), minus 15 bits when the mode
equals the left tile's and again for the above tile's. The chosen mode's histogram joins `accumulated`. Then
VP8LOptimizeSampling coarsens the predictor image when its modes are uniform in 2^k blocks.

GPU form (planned): the choice is serial over tiles (accumulated + neighbour bias), the work inside a tile is not.
Every term that is the same for all modes drops out: sum_Y slog(Y), the tile's pixel count and the accumulated total,
so a mode's relative cost is sum over the tile's NONZERO bins of slog(Y_i) - slog(X_i) - slog(X_i + Y_i) (at most 64
per channel for an 8x8 tile) + the bias terms; float32 with the stable difference X log2(X+Y) + Y log2(1 + X/Y). One
work-group walks the tiles (bounded launches, state in device memory): 14 threads walk the tile once per mode (the
fill-aware residuals, as PredictorModeKernel does today), 56 (mode, channel) threads count their 64 values and sum
the cost terms, one thread picks the first minimum and adds the chosen histogram to `accumulated`. Then the predictor
image at the measured bits (and the uniform-block coarsening). Check: size on Lore's frames and every WebP fixture vs
today; the existing decode / libwebp oracle tests keep the pixels exact. Next after it: cross-colour choice
(PredictionCostCrossColor, the same accumulated scheme) and the entropy-image clustering.

## ALPH byte parity with libwebp (planned 2026-12-08; Lore / SpawnGen: Save Animated WEBP vs ComfyUI)

State: lossy stills and animations are byte-identical with libwebp except the ALPH chunk's VP8L stream (our coder decodes
to the same plane but is not libwebp's lossless encoder). Every blended sub-frame of an animation carries ALPH, so a real
clip (Lore's LTX t2v, 25 x 512x352 q90: 19 of 25 frames) differs from ComfyUI's Pillow file there. Measured 2026-12-08
(CodecsTestBase.WebPLossyEncoderGpu_Animation_AlphSize_DefaultVsExactVsLibwebp): our exact-75 default is the smallest of
our settings (fixtures +22 B over libwebp, LTX m4 +1,352 / m0 -2,134); libwebp's own choice (`WebPAlphaFilter.Fast`,
on the accelerator, checked against a transcription) at 8 x method is larger in our coder (+320 / +1,900 / -1,714).

Goal: the ALPH payload byte-identical with libwebp's EncodeAlpha for alpha_quality 100, alpha_filtering 1, compression 1,
effort level = method 0..6. Then whole files match libwebp / Pillow / ComfyUI, and the default can be libwebp's own
(1-2 lossless encodes at quality 8 x method instead of 4 at 75: libwebp's sizes are the reference, parity first).

The path (libwebp 1.6.0 src/enc/alpha_enc.c EncodeLossless -> vp8l_enc.c VP8LEncodeStream): a green-only ARGB picture
(WebPDispatchAlphaToGreen: 0xff000000 | a << 8), exact, at most 256 values, so a palette is always possible.
- method 0 (low_effort): kPalette, kSortedDefault, LZ77 standard | RLE, one configuration.
- methods 1..6: AnalyzeEntropy picks the transform set (direct / spatial / subtract-green / spatial + subtract-green /
  palette); palette sorting kMinimizeDelta; two LZ77 trials (standard | RLE, box) when the palette has <= 16 entries;
  palette + spatial and no-cache trials only at method 5 quality >= 75 (never for ALPH: quality 40) and method 6 quality
  100 (brute force over every transform and sorting).
- quality 8 x method decides the rest: hash chain iterations 8 + q^2 / 128, the window (xsize << 6 above 25, else
  smaller), the colour cache search (off at <= 25), TraceBackwards (>= 25: methods 4..6), the histogram combining
  (GetCombineCostFactor, greedy / stochastic by quality); histo bits (9 - method with a palette, ClampBits),
  transform bits (method < 4: 6, 4: 5, > 4: 4).

Port order: a CPU reference (SpawnDev.Codecs.References, a statement-for-statement port), byte-identical with libwebp's
ALPH payloads first, then the accelerator path stage by stage against it (as the lossy encoder went):
1. Palette: GetColorPalette, the sortings (default, minimize-delta), the palette transform with pixel bundling (<= 16).
2. AnalyzeEntropy + the bit-size rules.
3. Transforms for the spatial choices: predictor (predictor_enc.c), subtract green, cross colour.
4. Backward references: hash chain, LZ77 standard / RLE / box, cache bits, TraceBackwards (backward_references_cost_enc.c),
   the choice by entropy.
5. Histograms: per tile, the histogram image, clustering (entropy bins, stochastic, greedy), bit costs.
6. Huffman: VP8LCreateHuffmanTree (libwebp's length limiting), StoreHuffmanCode, the VP8L bit writer.
In scope: ~6k lines of C (vp8l_enc 1.9k, backward references 1.9k, histogram 1.2k, predictor 1.1k, huffman 0.4k,
dsp/lossless_enc 0.8k). Near-lossless and the RIFF / VP8L header are not on the ALPH path.
Fixtures: a python generator (the oracle venv's libwebp via cffi) encoding planes through the lossy encoder with alpha
(alpha_filtering 1, methods 0..6) and extracting ALPH: masks, gradients, noise, small and odd sizes, and the blended
planes of Lore's LTX clip (dumped from our animation encoder, which decides the same rectangles and blending as libwebp).
Gate: ALPH byte-identical on every fixture, methods 0..6; then Lore's clip whole-file identical with ComfyUI's (EXIF aside).

- [x] 2026-12-08 CPU reference (SpawnDev.Codecs.References/Images/WebP/Lossless/, `DemoConsole alph-ref-check`):
      105 of 105 fixtures byte-identical, methods 0..6 (5536b4c, cf718db). The fixtures must come from Pillow's libwebp
      1.6.0: the `webp` cffi package bundles an older libwebp (float log tables; e.g. a 1x1 predictor image stays at bits
      6 where 1.6.0 raises it to 9), which wrote 14 of the first 105 payloads differently.
      Quirks for the accelerator port: method 0 runs standard LZ77 only (no RLE, no cache, no TraceBackwards) with
      kSortedDefault (a zero colour moves last above 17 colours and EncodePalette leaves it out); methods 1..3 (quality
      8..24) no cache, no TraceBackwards; 4..5 (32 / 40) the cache search and TraceBackwards; 6 (quality 100) 8 configs,
      each also without cache, plus box LZ77 at <= 16 colours. Colour caches start zeroed (0x00000000 hits at once).
      VP8LOptimizeSampling raises a uniform predictor / histogram image to 9 bits. A cleared histogram set zeroes is_used
      (HistogramRemap adds into the cleared outputs). OptimizeHuffmanForRle changes the counts in place. Clustering: a
      Lehmer generator from seed 1, a 9-entry pair queue. Floating point only in GetBinIdForEntropy and the log helpers for
      values >= 65536 (Math.Log); everything else integer.
- [x] 2026-12-08 CPU reference extended to libwebp's whole lossless + ALPH option surface (68099b5, 60613c5, b5e7b44):
      lossless stills 1039 of 1039 (methods 0..6, exact, near_lossless 0/40/60/80, -z 0..9, qualities 0..100, 22 sources:
      TestData/WebPLosslessLibwebp, `lossless-ref-check`), ALPH options 911 of 911 (alpha_q < 100 level reduction,
      alpha_filter none / fast / best, alpha_method 0 / 1: TestData/WebPAlphOptionsLibwebp, `alph-ref-check options`).
      Oracle: cwebp WITHOUT WIC (_ext/libwebp_1_6_0_build/cwebp-nowic/cwebp.exe; the Makefile.vc build reads input through
      WIC, which cannot read PAM); 1079 cross-checked identical with Pillow's libwebp. More quirks for the port: default
      lossless is not exact (alpha-0 pixels -> 0x00000000 before analysis; the predictor rewrites alpha-0 sources to the
      prediction's RGB pixel by pixel, in the per-tile trials and the final pass, and at x == 0 the previous row's top-right
      context); near-lossless = whole-image preprocessing only for direct / subtract-green configs (not below 64 x 64 / 3
      rows, strongest limit down to 1) + residual quantization inside the predictor otherwise (not mode 0, not borders,
      off with a palette); ALPH quality < 100: levels 2 + q / 5 up to 70 then 16 + (q - 70) 8, the pre-processing bit, no
      quality-100 search (m6 at lossless quality 48); QuantizeLevels is k-means in doubles (F64 Ieee on WebGPU); ALPH raw
      forces filter none; a larger lossless stream falls back to the raw filtered plane keeping the filter bits.
      Warm reference times 512x352: lossless photo m0 18.8 / m4 126 / m6 341 ms; ALPH mask m0 1.8 / m4 5.0 / m6 903 ms.
- [x] 2026-12-08 the entropy's doubles: FastSLog2Slow / FastLog2Slow (v >= 65536) use C * v * log(v) with the C library's
      log, so libwebp's bytes depend on the libm. The Windows CRT log (UCRT 10.0.26100.8521) is not correctly rounded;
      through libwebp's formulas it changes FastSLog2Slow at 10,455 v in [65536, 2^29) (deltas +-1 .. +-32, first 650066)
      and FastLog2Slow at none. Decision: parity is defined against the libm the fixtures and Pillow / ComfyUI on Windows
      use, so the accelerator computes Vp8lCrLog (correctly rounded, c557152) and applies that exception table
      (vp8l-gpu-check crlog-exceptions regenerates it); doubles via F64EmulationMode.Ieee on WebGPU / WebGL, native IEEE on
      CUDA (no FP contraction). A glibc libwebp may differ from both at such counts: libwebp's own platform dependence.
- [ ] NEXT: the accelerator path (byte-identical with the reference, stage by stage, as the lossy encoder went).
      SCOPE (TJ 2026-12-08: Codecs' goal is 100% coverage of every codec it supports, whatever a consumer uses): this is
      libwebp's whole VP8L encoder, not an ALPH special case. The same port encodes lossless stills, lossless animation
      frames and ALPH planes, with every libwebp option (exact, near-lossless, methods 0..6, qualities, -z presets,
      alpha_quality / alpha_filtering / alpha_compression), and replaces the current VP8L coder (WebPLosslessEncoderGpu's
      pixel half, which decodes exactly but is our own design) once it is byte-identical everywhere.
      Oracle: libwebp 1.6.0 built with MSVC (_ext/libwebp_1_6_0_build: cwebp / dwebp / img2webp, PAM input); the CPU
      reference (SpawnDev.Codecs.References/Images/WebP/Lossless) extended to the full option surface.
      DESIGN (Vp8lEncoderGpu, kernels in stage files mirroring the reference's C files; host = coordinator):
      - Every stage first as the reference's statements in ONE thread (bounded launches with state on the device for
        the long serial loops: LZ77 parse, TraceBackwards, the bit writer), checked stage by stage against the reference
        (the intermediate buffers, then the bytes) on the CPU accelerator through a DemoConsole check (no GPU needed),
        then CUDA / WebGPU. Then the measured hot stages in parallel, byte-identical by construction:
        - palette (GetColorPalette: a 256-entry presence pass for ALPH, a hash for RGBA), mapping + bundling,
          subtract green, the predictor / cross-colour residuals: per pixel (the per-tile mode choices stay serial over
          tiles: each tile's cost uses the accumulated histogram of the tiles before it).
        - histograms (AnalyzeEntropy, per-tile histograms): atomics; the entropy sums serial over the bins.
        - HashChainFill: pass 1 (each position's pair hash, from the run structure; chain = the previous position with
          that hash) by position + a sort or per-bucket scan; pass 2 (each position's best match through its chain)
          for EVERY position in parallel, then the reference's backward extension loop serially (which positions it
          searches vs extends), taking searched results from the parallel pass.
        - CalculateBestCacheSize: the 11 cache sizes in parallel (each serial over the refs).
        - the bit writer: each token's code length is known, so offsets by prefix sum and the words written in
          parallel (OR into words), the same bits.
        - clustering (Lehmer RNG, pair queue), Huffman trees, TraceBackwards' DP: serial; measure before deciding more.
      - Gate: ALPH fixtures (105 + the option set), lossless still fixtures, lossless animation fixtures byte-identical
        on CPU, CUDA, WebGPU (Chrome), WebGL where the kernels fit; then speed against the current coder (it must not
        be slower on Lore's LTX clip at the default settings, or the gap is the next item).
      - STATE 2026-12-08: every stage is on the accelerator and identical with the reference on the CPU accelerator
        (`vp8l-gpu-check` huffman, store, backrefs, entropy, cache, trace, box, cluster, palette, analyze, predictor,
        crosscolor, nearlossless, alpha), each red-checked. Doubles (QuantizeLevels, CrLog) still to run on CUDA / WebGPU.
      - ORCHESTRATION DECISION (2026-12-08): device-driven, no host readback before the final stream. In the composed
        encoder nearly every size is data-dependent (the palette's packed width, histo / transform bits after the palette
        choice, the predictor / cross-colour / histogram / palette sub-image sizes, cache bits, ref counts), so reading
        them back would cost a sync at each of libwebp's decision points. Instead: an encode is a chain of IMAGE ENCODES
        (palette, predictor image, cross-colour image, main image + its histogram image), each with a device JOB record
        (width, height, quality, low effort, cache bits, histo bits, ref count, chosen bits ...). One-thread PLANNER
        kernels write the records from libwebp's control flow (EncoderAnalyze's crunch configs, EncodeStreamHook's flags,
        ApplyPredictFilter's bits clamps, EncodeImageInternal's cache / histogram-image decisions). Every stage kernel
        reads its sizes from its job record (the host ints become the record; launch bounds such as max steps stay host
        ints); launch extents are the static worst case (from width, height, method, quality: host-known config) with
        guards and done flags. Best-of trials (crunch configs, LZ77 sub-configs, the cache / no-cache pair, ALPH filters)
        compare byte counts on the device (strict <, libwebp's order). The host reads back the final stream only.
      - COMPOSITION PROVEN (2026-12-08, d919005 + 9ea42ff): Vp8lGpuEncodeHarness (DemoConsole test tool: libwebp's
        VP8LEncodeStream / EncodeAlph control flow with every data step on the accelerator stages, the harness reading
        the decisions back) gives 1039 of 1039 lossless .webp files, 105 of 105 ALPH and 911 of 911 ALPH-option payloads
        byte-identical with libwebp 1.6.0 on the CPU accelerator (`vp8l-gpu-check encode-fixtures`, `encode-alph`,
        `encode-alph options`), and 228 of 228 streams identical with the reference (`encode`). Next: the same gates on
        CUDA / WebGPU, then the library's device-driven Vp8lEncoderGpu (job records) under those gates, then speed.
      - LIBRARY ENCODER DESIGN (each harness readback -> a device mechanism; the harness is the template):
        * Host-known per call: width, height, method, quality, near_lossless, exact (+ ALPH: alpha options). From these
          the host lays out a STATIC launch plan: the most crunch configs this config can produce (m6 q100: 8 = direct,
          spatial, sub-green, spatial+sub-green, palette x 2 sortings, palette+spatial x 2; m5 q >= 75: 2; else 1), the
          LZ77 sub-configs (1, or 2 when a palette <= 16 is possible), the cache / no-cache trials (doNoCache: 2), the
          ALPH filter trials (none / fast: up to 2; best: 4). Every slot's kernels are launched; a slot's ACTIVE flag
          (written by a planner kernel) makes them return at once when libwebp would not run that slot.
        * Job records (ints, in one control buffer): picture (w, h, palette size, histo / transform bits,
          red_and_blue_always_zero, the crunch configs), per config slot (flags, current width, cache bits, predictor
          min / max bits, chosen bits, sub-image sizes), per image encode (w, h, quality, cache bits max / chosen,
          histogram bits, cluster count, histogram image size). Planner kernels (one thread) write them from libwebp's
          control flow; stage kernels read their sizes from the record (host ints become record reads), launch over the
          static worst case (from w, h) and guard on the record's size.
        * Reference lists carry their count (refs[0], done: 238f5f9); libwebp's swap / clone of lists become device
          copies under a flag (copy-if-better: a decision kernel, then the copy over the worst-case extent).
        * Bit writers: words + state on the device. A trial = copy the prefix writer (bwInit), write, then
          select-if-smaller into the best writer (decision kernel -> words copy -> state copy; strict <, libwebp's order).
          Three writers live per level (prefix, trial, best), reused across slots.
        * Readback: the best writer's state + words once at the end (size first if the caller's buffer needs sizing).
      - CUDA (2026-12-08, RTX 4070, 72cb9e2): ALPH 105 of 105 and lossless 677 of 677 run byte-identical (the rest not
        yet run: slot cap), QuantizeLevels' doubles 936 / 936. SPEED is the gap: the predictor search is 86% of the ALPH
        gate (169.6 s over 84 calls: libwebp's tile walk on one thread), clustering 10%. Next: the predictor search on
        one workgroup (the tile walk stays serial; inside a tile the 14 modes' residual histograms and their costs are
        independent, computed in parallel between barriers; the first-minimum pick and the accumulation serial), then
        clustering's hot loops, measured on CUDA after each.
      - CUDA after the group kernels (362bdf9): lossless 1039 of 1039 and ALPH 105 of 105 byte-identical on CUDA (the
        whole lossless gate now passes on a GPU). ALPH gate stage time ~197 s -> ~20 s (predictor search 169.6 -> 5.2 s,
        clustering 19.7 -> 5.6 s). Stills profile: cross color 61% (107 s over 398 calls, still one thread: each tile's
        candidate costs are serial in libwebp, but one cost's transformed histogram and 256-bin entropy are not), then
        clustering 25%. Next: cross color on one workgroup.
      - LIBRARY ENCODER (2026-12-08 evening): Vp8lEncoderGpu (internal, SpawnDev.Codecs/Images/WebP/Lossless) is fully
        device-driven: GetBackwardReferences (Vp8lRefsPlanGpu), EncodeImageInternal's trials, clustering's
        entropy-combine branch, the best-of writers, the transforms' bits / sub-images, ALPH's trials and raw fallback,
        and EncoderAnalyze / EncodeStreamHook as per-slot plans (Vp8lStreamPlanGpu: the host launches the most crunch
        configs the config can produce; gates and 0-sized jobs switch off what libwebp skips). EncodeStill: device RGBA
        in, the .webp assembled on the device (Vp8lContainerGpu), the length the one value read back; EncodeAlph from a
        device plane likewise. The checks run these paths (CPU accelerator: composed encodes, ALPH options, fixtures).
        Cross color on one workgroup: 384 / 384 on CUDA, the stills' cross-color time 107 -> 28 s.
        NEXT: CUDA gates on this build; `vp8l-bench` on Lore's LTX frame (512x352) against the current coder, then the
        hot stages it shows; the public API (Method, NearLossless options; defaults) and replacing the current coder.
      - PUBLIC OPTIONS (2026-12-08, ccd055e): WebPEncodeOptions.Method / NearLossless (Quality now a float) and
        WebPAlphaEncodeOptions.Method / AlphaQuality route to the libwebp-exact encoder (plain files = cwebp's bytes;
        VP8X / ICCP / EXIF / XMP around the identical VP8L chunk). Defaults still the current coder until the CUDA bench.
        Clustering's merge runs over the group (958e1a8). Fixed: StochasticGroupKernel's entry flag read raced thread 0
        (hang at a barrier). Unit tests Vp8lEncoderGpu_* / WebPLosslessEncoderGpu_*MethodOption* await the GPU lanes.
      - WGSL (2026-12-08, 333f8d6): all 109 encoder kernels validate with naga; 3.74M chars in all. Largest:
        StoreHuffmanCodesKernel 422k, StochasticGroupKernel 262k (one CandidateCosts site), SearchGroupKernel 250k,
        TransformGroupKernel 227k, GreedyGroupKernel 206k, CombineEntropyBinKernel 199k, Trace DistanceOnlyKernel 186k,
        Predictor CopyKernel 133k (why so big for a copy: look). Browser compile time is the cost to measure.
        Explicit-frame animations honour Method / NearLossless (9855e29). Cross color + clustering launch 256 threads
        (af1683c; VP8L_GROUP=64 to A/B on CUDA).
      - CUDA SLOT 2026-12-08 13:23 (RTX 4070, this build): fixtures 1039/1039, ALPH 105/105, ALPH options pass, api 13/13,
        the 4 new unit tests pass on CPU / CUDA / OpenCL / Velocity (PMT). BENCH (warm, best of 3): apple 512x512 still
        m0 281 ms, m4 4.3 s, m6 7.0 s vs the current coder 66 ms (285,522 B; m4 276,628 B); LTX 512x352 m0 166 ms, m4 2.5 s,
        m6 4.3 s vs 97 ms (111,948 B; m4 104,186 B). ALPH blocks8: m0 126 ms, m4 0.7 s, m6 26.8 s (!) vs 87 ms. Group 64 vs
        256: stills ~4% faster at 64, ALPH 10-25% faster at 256 (kept 256). Profile (all runs): predictor search 30%,
        cross color 14%, trace backwards 12%, clustering 12%, cache size + local cache 14%. DEFAULTS STAY the current coder
        (libwebp-exact = opt-in via Method) until the speed gap closes.
      - BROWSER (WebGPU) findings: (1) every VP8L group kernel exited its loop mid-body on storage values: Tint refused
        them; fixed in SpawnDev.ILGPU 5.4.67-local.1 (Data) + barriers at loop level in clustering (8e51640): all 109
        kernels pass Tint. (2) COMPILE TIME: the IEEE f64 emulation (F64EmulationMode.Ieee, for Vp8lCrLog's correctly
        rounded log in FastLog2 / FastSLog2 above 65535) makes D3D's FXC take minutes per kernel under Dawn/Node
        (CombineEntropyBin 905 s, Analyze.Choose 399 s; Dekker 7 s); Chrome did the whole encoder in ~200 s (DXC?), still
        far over the browser lane's flat 30 s test cap. NEXT: an f64-free slow path (the double expression's exact
        rounding emulated in integers: CR ln(v) in fixed point, then libwebp's fl(fl(K v) L) + .5 as positive-normal soft
        double ops) so the entropy kernels need no f64 at all; lazy kernel loads per stage; a browser-sized test sample.
        Offline checker: scratchpad wgslcheck.mjs (node + @kmamal/gpu; MODULE_ONLY=1 = Tint only).
      - 2026-12-09 (after 1.1.7): integer slow logs (no f64 in the entropy kernels: FXC 905 s -> 8 s), paced replay in
        browsers (WebGPU lane byte-identical, no device loss), kernel loads started together (Chrome cold 22 -> 13 s),
        cache walks budgeted by pixels + LaunchScale 8 on the one-thread loops. RTX 4070 now: still 512x512 m0 245 ms,
        m4 2.6 s, m6 3.9 s (current coder 65 ms); ALPH 512x352 m0-m5 0.18-0.26 s (current exact-75 85 ms, 645 B vs
        libwebp's 527 B), m6 17 s = libwebp's q100 m6 (every entropy mode and cache trial) on serial stages: stochastic
        clustering 27%, predictor search 25%, trace backwards 21%, box 10%. NEXT for m6 / stills: those four.
        Since: predictor search source-only residual tasks (61377ce; m4 2.48 s, m6 3.70 s, ALPH m6 16.2 s); group 512 /
        1024 measured no help (1024: CUDA too many resources). NEXT (design): clustering's CandidateCosts is one thread a
        (pair, population) PopulationCost: split its bins over threads with per-part VP8LBitEntropy stats + streak runs,
        merging the parts' boundary runs in order (a streak crossing a part edge joins); trace backwards is libwebp's
        sequential cost-manager DP (no split: fewer launches only); box 10%.
        MEASURED (VP8L_TIMING cluster stats, CUDA): 85-89% of the stochastic iterations are in calls that start with >= 256
        histograms (ALPH blocks8 m0..m6: 8,848 of 10,364; stills: 35,392 of 40,064), whose >= 128 candidate pairs x 5
        populations already fill a 256-thread group: the bin split would help only the tail. Cost ~0.46 ms an iteration
        (ALPH), far above the arithmetic: NEXT measure where (suspects: FastSLog2's slow integer path on large merged counts
        of flat planes, thread 0's serial push / queue work, launch shape 7 iterations a launch).
        A/B (a cheap placeholder for the slow log): same bytes, same time: the slow log is not hit. The cost is the SHAPE:
        the whole stochastic phase is ONE workgroup (one SM of 46), each candidate cost a per-thread serial loop over two
        global histograms (~560 uncoalesced loads, little latency hiding). DESIGN NEXT: per iteration, the candidate costs
        as their own launch over a grid (5 x pairs tasks, a warp a task reading coalesced bins), the draw / push / merge
        decisions as small one-group launches between them, a done flag making extra launches no-ops (host launches
        3 x the outer limit); measure CUDA (launch count vs the 4.7 s) and the browser (paced launches) before adopting.

### Large-frame ALPH speed (2026-12-10, SpawnGen LTX saves at 1344x960)

Measured (Chrome, RTX 2060, 1344x960 x 65, lossy q80 m4): lossy + anim ~43 s in every alpha mode; the alpha coder 241 s with
libwebp's m4 alpha (ComfyUI-exact), 78 s at alpha m0, 45 s for the old default. CUDA (RTX 4070, 24 frames) agrees: alpha ~75%.
Done in 1.1.12-local: GetColorPalette parallel (one thread scanned the plane), the box search parallel (libwebp's serial seed
reduced to an O(1) pick), TraceBackwards' back walk / follow budgeted by pixels. CUDA save 25.3 -> 19.4 s, the same bytes.

**Left: the trace DP (CostManager), ~45% of the alpha time.** BackwardReferencesHashChainDistanceOnly is an exact shortest
path over a sorted interval list: serial within one trace. But one 1344x960 plane runs ~14 traces from INDEPENDENT encodes:
libwebp's FAST alpha filter encodes the plane twice (no filter, the chosen filter), and each VP8L encode tries several crunch
configs; the candidates only meet when the smallest is picked. Their DPs (and the other serial one-thread stages: hash
chain, lz77, rle, cache walks) could run side by side, a thread (or group) per candidate, in one launch.
Design sketch: record each candidate's launches into its own list (the recording already exists for the paced replay), then
replay the lists interleaved so each "step k" of all candidates goes out as one launch with one thread per candidate (the
kernels take a job index and per-candidate buffers). Requires: every serial stage's kernel to accept a candidate dimension;
per-candidate scratch (no shared buffers between concurrent candidates: see the concurrent-streams rule); the final pick
unchanged. Expected: the serial stages' time divided by the candidates in flight (2-7), on CUDA and in browsers alike.

Code facts for the first step (2026-12-11): at m4 a VP8L encode has ONE crunch slot (KindAnalyzed) and TWO sub-configs in
EncodeImageInternal (Standard|RLE, then Box: Box's job is 0 x 0 unless the palette has at most 16 colors, so an LTX ALPH plane,
2 colors, runs both). The sub-configs share mutable state: one bit writer `bw` (reset from bwInit per trial), one refsArray (3
Refs reused by both), `best` / bwBest (KeepIfSmaller / _bestDecideGated in order). So batching even only their traces needs:
per-sub-config Refs and Bw, GetBackwardReferences split at the trace (phase 1: LZ77 / RLE / box + plan for both; phase 2: a
batched DistanceOnlyKernel, one thread per sub-config job; phase 3: each sub-config's follow, trials and best-of in libwebp's
order). The ALPH encode's two filter trials (FAST: none + the chosen one) are a second, independent pair above that. First
measure the split: the main image's traces vs the sub-images' (histogram / transform images, tiny but many calls).

Measured + tried (2026-12-11, CUDA, 1344x960 x 24, 23 ALPH encodes): the main image's traces are 5858 ms of 5880 (92 calls =
4 per encode: 2 filter trials x 2 sub-configs; sub-images 22 ms). Batching the 2 SUB-CONFIGS' DPs (DistanceOnlyBatchKernel, one
workgroup a candidate, per-sub-config refs, GetBackwardReferences split at the trace) was byte-identical on every gate but gave
NOTHING (save 19.40 -> 19.25 s, trace 5952 ms): on these 2-color ALPH planes the box sub-config's trace is near-trivial, so the
heavy pair is the 2 FAST FILTER TRIALS (two whole VP8L encodes of different planes). Reverted (it doubled the refs memory for
no gain); the patch is kept outside the repo. Next attempt: the filter trials, which needs the two encodes' recordings merged
step by step (same host op sequence shape for the same plane size and options) or a candidate dimension at the stream level.

**Resolved better (2026-12-11, 5d35822a):** the second FAST trial was a port bug, not a libwebp cost. libwebp encodes each filter in
its FAST map once, and for planes of at most 16 colors the map is NONE alone; the port always ran two trials, the second a full
duplicate that never wins. GateSlotKernel now switches off the trial libwebp does not run: 1344x960 x 24 on CUDA 19.4 -> 13.3 s,
trace 5952 -> 3027 ms, the same bytes. Batching the filter trials is moot for such planes (one trial left); it only matters
for planes over 16 colors whose map holds none + a filter.

## WebP lossy ENCODE (next; Lore/SpawnGen priority 2)

State 2026-10-22: lossy DECODE is done (VP8 full decoder + libwebp-exact YUV->RGBA + ALPH, bit-exact with libwebp on 168
fixtures). The existing `Vp8KeyframeEncoderGpu` is a v1 (every macroblock DC_PRED, no loop filter, default probabilities,
one partition): valid VP8, far from libwebp in size at equal quality. Wrapping it in RIFF alone would ship a encoder that
loses to every generator, so the encoder is upgraded first. Parity target: libwebp `-m 4` (Pillow `method=4`, the default).

- [~] E1 RGBA -> YUV 4:2:0 kernel = libwebp's default import (picture_csp_enc.c: Y from linear coefficients, U/V from the
      gamma-corrected 2x2 average, `USE_GAMMA_COMPRESSION`) + `WebPCleanupTransparentArea`: `WebPRgbaToYuvGpu`, equal to
      libwebp's own planes on 74 fixtures on the CPU lane; GPU / browser lanes still to run.
- [x] E0 CPU reference: `Vp8LossyEncoderReference` (References) byte-identical with libwebp on 552 files, methods 0..4.
      The accelerator encoder (E2..E6) is checked against it stage by stage (same YUV in -> same bytes out).
  Accelerator design (from the port): (a) analysis is per-macroblock independent (libwebp imports the boundary from the SOURCE),
  so it is one thread per macroblock; (b) k-means + segment parameters are one thread; the quality -> quantizer power law
  (`pow` in doubles, which WGSL lacks and which must round like libwebp's) becomes a host-built table indexed by the segment
  alpha: the host computes it from the CONFIG only (quality, sns), never from pixels; (c) the RD loop is serial across
  macroblocks by construction (the token probabilities are refreshed every mb_count/8 macroblocks from the statistics of all
  earlier ones, and every decision uses them), so it runs as ONE work-group walking the macroblocks in raster order, chunked
  per macroblock row per launch, with the parallelism INSIDE a macroblock: the 4 I16, 10 I4 (per 4x4 block) and 4 UV candidate
  reconstructions are evaluated by separate threads and reduced to libwebp's choice (first index of the minimum score; the
  I4 early-out never changes that result; the I16 flatness flag is a prefix-AND over the modes); (d) token emission, header and
  RIFF assembly are single threads.
- [x] E2..E6 (opaque pictures, methods 3 / 4, one partition): `WebPLossyEncoderGpu` byte-identical with libwebp on CPU,
      CUDA, OpenCL (222 fixtures). Open: browser lanes; methods 0..2, 5..6 (trellis); 2/4/8 partitions;
      parallel candidate evaluation inside a macroblock (performance).
- [ ] **Lossy in the BROWSER (2026-11-19, top priority)**: SpawnGen's site Text-to-video (25 LTX frames 512x352, lossy q90
      method 4) spends 120.6 s of ~155 s in Save Animated WEBP in Chrome (WebGPU / D3D12) on an RX 590: ~4.8 s per frame
      (Lore, Codecs 1.1.1). Same GPU, same tests: WebGPU 6-7x CUDA on the lossy animation tests (39.4 vs 5.4 s), Wasm
      ~14x. MEASURED 2026-11-19 (Probe_DispatchCost_AndLossyFrameTime, 4070, warm, 512x352 q90): the RD loop is 5 x 704
      = 3,520 launches per frame (not 17,600 as first said); one empty dispatch costs CUDA 7.3 us, WebGPU 43.6 us, Wasm
      528 us; the frame takes CUDA 272 ms, WebGPU 759 ms, Wasm 9.6 s: dispatch overhead is 9-20% of a frame, NOT the main
      cost. ~80% is the per-macroblock work run one macroblock at a time (each stage one small work-group: the GPU is
      nearly idle). The wavefront below gains mainly by running a diagonal's macroblocks at once (occupancy).
      DESIGN of the macroblock wavefront, byte-identical (checked against the stage code 2026-11-19):
      - order inside a probability window (the refresh every max(mbCount >> 3, 96) macroblocks in raster order): diagonals
        d = x + 2y; (x, y) needs (x - 1, y) (left samples, left nz / derr) and (x + 1, y - 1) (top-right samples); yTop[x]
        is written by (x, y) after (x, y + 1)'s readers of row y ran (x + 2y < x + 2y + 2), so one yTop row stays correct;
      - per-row state for the rows in flight: left samples (sb BLeft), left nz (si ILeftNz), left derr (si ILeftDerr), the
        output-buffer swap (meta RowOutBuf / RowOut2Buf); per-macroblock scratch (sb BIn / BOut*, si IRdScalars, ...) for
        every macroblock of a diagonal;
      - tokens: RecordTokens appends to one stream in raster order and RecordStats updates saturating counters (halving at
        0xfffe0000: ORDER-DEPENDENT once a counter saturates inside a window) -> per-macroblock token slots (with the stat
        index), then one serial pass per window in raster order applies the stats and compacts the tokens; SizeP0 is a sum
        (order-free);
      - launches: each stage once per diagonal (a work-group per macroblock): ~mbW + 2 mbH diagonals per frame plus the
        window seams, ~400-500 dispatches per 512x352 frame instead of 3,520, each running up to ~20 macroblocks at once.
      Guard: every lossy byte-identical-with-libwebp test (they pin the bytes), the Pillow oracles, all six backends.
      DONE 2026-11-20 (see CHANGELOG): stages per diagonal, per-row scratch and token buffers, window pass (atomic counts;
      ordered replay only for a counter that can saturate inside the window). 222/222 libwebp cases; RTX 4070 512x352 q90
      272 -> 185 ms CUDA. Traced CUDA frame after it: RD stages 109 ms, window 30 (one group, before the atomic version),
      finish 43 (the token partition on ONE thread).
- [ ] NEXT (measured 2026-11-20, webp-anim-bench lossy q90 m4, Lore's 25 frames, OpenCL RTX 4070, warm): 414 ms per frame,
      302,636 B; the ALPH plane's EXACT filter trials (4 full lossless encodes, each with strategy trials + cache search,
      host readback per step) are ~2/3 of it, the lossy RD stages ~1/3. The fast estimate (--alpha-fast 1) gives 148 ms but
      307,014 B (+1.4%): not allowed (size is never traded for speed). Plan: the 4 trials in LOCKSTEP with the same choices
      and bytes - a child encoder per trial (own buffers; the plane is small), their awaits interleaved so the host round
      trips overlap (one sync covers 4 trials' queued kernels). Open point: on desktop the interleaved continuations may
      launch from different threads on one stream - run them under a single-threaded scheduler, or prove the stream is
      thread-safe. Guard: ALPH bytes identical with and without lockstep on every lane (a tests-only switch), Lore's
      302,636 B file unchanged.
- [x] DONE 2026-11-20 (CUDA 43 -> 1 ms per 512x352 frame; frame 272 -> 96 ms with the wavefront): the token partition in parallel, byte-identical (VP8 bool coder; the finish step's 43 ms on CUDA, far more on
      WebGPU where one thread is slow). The coded stream is the big number sum over tokens with bit 1 of
      (split + 1) << (shifts after the token), written in bytes; the 0xff run and the carry into the previous byte are that
      big number's carries. So: (1) the range sequence: chunks of K tokens, each chunk run from all 128 possible start
      ranges (range is 127..254 after normalisation) -> per chunk a map start -> (end range, shift total); compose the maps
      over the chunks in order (one thread, N / K steps) -> each chunk's true start range and bit offset; (2) each chunk
      rebuilds its slice of the big number from its true start (its own bits plus a carry out); (3) add the slices at their
      bit offsets with a carry-lookahead scan over bytes (generate / propagate); (4) the final flush as VP8BitWriterFinish.
      Guard: the token partition bytes of every lossy libwebp case, plus a stress stream of all-0xff runs and long carries.
      MODEL CHECKED 2026-11-20 (Python, 5,000 random streams incl. extreme-probability runs): after any token the writer
      state equals the big number exactly: int(written bytes ++ 0xff x run) << (16 + nb) + value == sum(add_i << (own shift
      + all later shifts)), with 8 + nb + 8 x (bytes + run) == the total shift count. So the parallel pass can produce the
      bytes plus the end state (value, nb, run, range), and VP8BitWriterFinish runs on it unchanged (one thread, a few bits).
      Rebuilding the end state: with t = total shifts - 8, bytes + run = ceil(t / 8) and nb = t - 8 x that (in (-8, 0]);
      the writer may hold a pending carry in value (220 of 5,862 model streams), so its bytes can differ from the big
      number's digits; a writer rebuilt as (digits up to the trailing 0xff run, run = that run, value = big mod
      2^(16 + nb), the range from the scan) finishes to the SAME bytes in all 5,862 (scratchpad boolstate.py). Chunk
      slices can be summed into the global number by 32-bit atomic adds with carry propagation (order-free); slices overlap
      deeply where a chunk shifts little (high-probability runs), so no fixed neighbour-overlap assumption.
- [ ] Speed (2026-11-14, Lore: SpawnGen would use lossy for quick previews if it were fast). Measured: 25 LTX frames 512x352
      q80 on the RTX 4070, 2.15 s per frame (libwebp 40 ms, same bytes). The RD loop is 5 one-thread launches per macroblock
      (3,520 per frame at 512x352). Two independent steps, both byte-identical by construction:
      (1) candidates in parallel inside a macroblock, as (c) above; (2) a wavefront INSIDE each probability window: the level
      costs change only at the refresh every max(mb_count >> 3, 96) macroblocks (raster order), so between two refreshes a
      macroblock depends on earlier ones only through its left / top / top-right reconstruction, the nz and DC-error
      contexts: (x, y) runs after (x - 1, y) and (x + 1, y - 1), the window's first macroblock after the previous window.
      Tokens go to per-macroblock slots (compacted in raster order before the finish), statistics by atomics (sums).
      Steps per window ~ mb_w + 2 * rows: 1080p 8160 macroblocks -> ~1100 steps. To check against Vp8LossyEncoderReference statement by
      statement before building: no other cross-macroblock state (the I4 header-bit limit is per macroblock; the skip
      probability is computed after the loop).
- [ ] Speed, measured 2026-11-16 after the parallel mode decisions (Intra4 b15ccc0, Intra16 b2fd417, UV a112805; same bytes):
      Lore's LTX frames (512x352 q80, CUDA, traced, ms per frame): RD prepare 174 (the probability refresh + import + the
      I16/UV predictions, one thread), I16 89, I4 83, UV 41, record 24; analysis + setup ~220 (includes the first frame's
      compile); the ALPH plane ~516 (the frames have transparency): `EncodeAlphaAsync` with `Filter = Auto` at quality >= 50
      (the lossy default: quality 75) encodes the plane with EACH of the 4 filters to measure them, then once more - five
      full lossless encodes. libwebp's default (`alpha_filtering = 1`, fast) picks the filter from an estimate and encodes
      once. Next: measure the ALPH size of the estimate vs the exact trial on Lore's frames and the fixtures; if the exact
      trial is smaller, keep it but make it cheaper (the 4 measuring passes share the analysis; run them as one pass with
      4 outputs); never ship a bigger default without that measurement (speed is never bought with size).
      2026-11-16/18 state: the exact trial is kept (the estimate is +2% on Lore's animation, up to +41% on small planes;
      `ExactFilterChoice = false` opts out). 3b837d3: no fifth encode (the winner's stream is kept) and the colour analysis
      in parallel: 16 frames 912 -> 759 ms per frame. Traced totals left over 16 frames (CUDA): trial predictor 1553, trial
      raw 1138, cache 712, emit header 573 ms. NEXT (byte-identical by construction): the 4 filter trials in LOCKSTEP -
      EncodeStreamAsync's host decisions (strategy by estimated bits, colour-cache size, meta groups) are per trial and
      independent, so run the four trials' stages side by side (four planes in flight on separate work / token buffers,
      one SynchronizeAsync + one meta readback per stage for all four instead of one per trial and stage). A 512x352 plane
      fills a small part of the GPU per launch; four at once fill more, and the host round trips drop 4x. Measure the
      split between GPU time and sync / launch overhead per stage first (trace with and without the waits), then build.
      MEASURED 2026-11-19 (Nsight Systems, lossy, 8 frames): GPU-bound, not sync-bound - 4.5 s of kernel time, the LZ77
      copy search (SearchKernel 1310 + LinksKernel 443 ms) the largest part, 32 tokenisations per alpha frame; 45,556
      launches cost 233 ms of API time. So lockstep is NOT the lever; d79a21b reuses the copies across the cache trials
      instead (lossless anim -16%, lossy -4%). Left: a strategy chosen before the last trial is re-applied and searched
      again (keep its copies, or its tokens, instead); the search itself (chain depth 32 on every position).
      DONE 588aabe (best strategy's copies saved / restored). PROFILE 2026-11-19 after 1.1.1 (Nsight, lossless WebPAnimEncoder
      animation, 25 LTX frames, RTX 4070): 8.2 s of kernel time, of which 2.2 s is the bench's PNG decode (InflateStepKernel).
      Encode: ParseKernel 1228 ms (one thread: the greedy parse), TransparentFillKernel 1196 (one thread per chunk: transparent
      pixels take their predictions in raster order), LinksKernel 1048 (one thread per 16384-position block: ~11 threads per
      frame), ClusterAssign 669, chooser WalkKernel 581, Emit 263, BuildCodes 189; SearchKernel no longer in the top. NEXT,
      byte-identical by construction: (1) parse in parallel segments: each segment parses speculatively from its own start;
      a segment's true entry is where the previous segment's parse crosses into it, and the speculative parse is right
      from the first start both parses share (greedy parses resynchronise within a few tokens), so only the short prefix
      before that meeting point is re-parsed; (2) the fill as a wavefront (x + 2y, as the chooser's fill) or over runs of
      transparent pixels only; (3) the links as a sort by (key, position) instead of a serial walk per block.
- [x] ALPH (transparency, 2026-10-25): VP8X + ALPH + VP8, VP8 chunk byte-identical with libwebp, alpha exact (145 fixtures, CPU).
- (superseded by the summary above; kept for the design notes) E2 intra mode decision: I16 (DC/V/H/TM), I4 (10 modes) and UV (4 modes) chosen by distortion + lambda * rate like
      libwebp method 4 (`VP8Decimate`: score = SSE * RD_DISTO_MULT + lambda * bits, with the spectral-distortion term
      `tlambda` for I4/I16); per-macroblock recon stays on the accelerator (wavefront, like the decoder).
- (superseded) E3 segmentation (4 segments from the per-macroblock alpha = DCT-histogram "complexity", k-means like
      `VP8SegmentMap`), per-segment quantizer and filter strength; the quality -> quantizer mapping of `VP8SetSegmentParams`.
- (superseded) E4 token statistics pass + coefficient probability updates (`VP8WriteProbas` decisions by savings), skip probability,
      `mb_no_skip_coeff`; partitions 1/2/4/8.
- (superseded) E5 loop filter strength (`VP8AdjustFilterStrength` default: from quantizer and sharpness 0), simple/normal filter.
- (superseded) E6 container on the accelerator: RIFF + `VP8 ` (simple) or VP8X + `ALPH` (alpha via `WebPLosslessEncoderGpu.EncodeAlphaAsync`)
      + ICCP/EXIF/XMP; animation of lossy frames.
- [ ] Gate (the JPEG encoder's bar; methods 3 / 4 opaque + alpha met at up to 640x480 - 1920x1080 / 4000x3000 and methods 0..2, 5, 6 open): libwebp's lossy encoder is deterministic, so for Pillow's defaults (method 4 =
      RD_OPT_BASIC, no trellis, sns 50, filter strength 60, sharpness 0, 4 segments, 1 partition, pass 1) our file is
      BYTE-IDENTICAL to libwebp's for the same pixels and quality, on a corpus of photos / graphics / text / alpha at
      quality 0..100, including 1920x1080 and 4000x3000. Intermediate checks while porting: our CPU reference decoder parses
      both files, so segment map, quantizers, filter level, per-macroblock modes and probabilities can be diffed field by
      field before the bytes match. Other methods (0..3, 5, 6) after method 4 is byte-identical.

## Animation API (APNG / GIF / WebP share it)

`ImageFrameInfo` (Images/ImageTypes.cs) describes a frame's rectangle, duration, disposal and blend. Every animated format
adds, next to `ReadInfoAsync` / `DecodeAsync` (which return the first / default frame as before):

```csharp
Task<ImageFrameInfo[]> ReadFramesAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength);      // small host metadata
Task<ImageInfo> DecodeFrameAsync(ArrayView1D<byte, Stride1D.Dense> file, int fileLength, int frameIndex,
                                 ArrayView1D<byte, Stride1D.Dense> output, PixelFormat format = PixelFormat.Rgba8);
// + managed (ReadOnlyMemory<byte>) and [SupportedOSPlatform("browser")] TypedArray overloads of both
```

`DecodeFrameAsync` returns the FULL CANVAS (`ImageInfo.Width x Height`) as it looks while frame `frameIndex` is displayed:
frames 0..frameIndex are decoded and composited on the accelerator honouring each frame's `Blend` and the previous frames'
`Dispose` (compositing is a kernel; the canvas never visits the host). A decoder may keep the last canvas to make
sequential access O(1) per frame; random access may re-composite from frame 0.

### GIF (first animated format; APNG / WebP follow the same shape)

* `GifDecoderGpu.ReadFramesAsync` / `DecodeFrameAsync` exactly as above; the loop count has no shared type yet, so
  `ReadLoopCountAsync` (three overloads) returns the NETSCAPE value (0 = forever, -1 = no extension before the first image).
  When APNG / WebP land, `num_plays` / loop count should join `ImageInfo` and `ReadLoopCountAsync` can forward to it.
* `GifDecoderGpu.Compositing` (`GifCompositing.Pillow` default, `.Web`): the decoder is bit-exact with Pillow 13
  (`Image.seek(k)` + `convert("RGBA")`) in `Pillow` mode, including Pillow's own quirks (sticky disposal, palette colour kept
  under alpha 0, background-colour disposal fill, identity-ramp palettes read as gray); `Web` is what browsers show.
  Frames that extend past the logical screen are clipped in both (Pillow grows its canvas, so no Pillow truth exists for them).
* Compositing is planned on the host as a few ints per frame and executed by one kernel (`OpFillRect / OpFillCanvas / OpSave /
  OpRestore / OpDraw`); LZW is one thread per frame, frames in parallel (batches of 64, 32 MB of palette indices).
* Encoder: `GifEncoderGpu` (`EncodeAsync` for a picture, `EncodeAnimationAsync` for frames stored back to back, three overloads each). Exact palette via
  `ExactPaletteBuilder`, else median cut + nearest colour on the accelerator, `GifDither.Ordered / FloydSteinberg` optional; LZW in 32768 pixel segments
  (one thread each, a clear code between them, bits concatenated on the accelerator). The algorithms are documented in `GifEncoderKernels.cs` and
  re-implemented independently in `scripts/images/make_gif_encoder_fixtures.py`, whose files the tests compare byte for byte.

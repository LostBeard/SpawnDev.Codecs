# Status

What is verified, on which backend, and how. "Verified" means a test that compares against a reference
implementation (never against this library's own output) passed on that backend, with its guard red-checked. Dates are
the last run of the named lane. Updated 2026-12-12 (the 1.1.15 gate below; a cell keeps the date of the run behind it; counts are
passed / failed, skips are gated or CPU-only tests).

**2026-12-12, release 1.1.15 (commit 0f209243), SpawnDev.ILGPU 5.4.74: every class on every lane.** CUDA, OpenCL and Velocity
1280 / 0 each, the CPU accelerator 3456 / 0, WebGPU 1273 / 0, Wasm 1273 / 0, WebGL 410 / 0 (5 h), no failure. New since 1.1.6:
lossy WebP methods 0-6 (1.1.7); libwebp-exact lossless (`WebPEncodeOptions.Method` / `NearLossless`) and ALPH
(`WebPAlphaEncodeOptions.Method` / `AlphaQuality`) (1.1.8), so lossy files with transparency are byte-identical with libwebp;
their speed in browsers (1.1.9 - 1.1.13); smaller BCn and VP9 shaders (1.1.11); the PNG (1.1.14) and WebP (1.1.15) encoders'
heaviest WebGPU kernels precompiled into the DLL.

**2026-12-10, release 1.1.11 (commit 19601f9d), SpawnDev.ILGPU 5.4.67, on an RTX 2060 PC (NV1080).** Every desktop lane green,
including the AV1 tests that read with ffmpeg 9.1; the browser phase 2958 / 0 after four WebGPU GIF tests that had timed out
while another session shared the GPU passed alone. Its 1.1.9 gate on the same PC found the WebGL BCn programs too large for
ANGLE's D3D11 compiler and the VP9 keyframe decoder near the 30 s cap (Plans/findings-nv1080-rtx2060-2026-12-09.md), fixed in 1.1.11.

**2026-11-25, release 1.1.6 (commit 25b43b3), SpawnDev.ILGPU 5.4.49: every class on every lane.** CUDA, OpenCL and Velocity 1265 / 0 each, the CPU accelerator 3440 / 0, WebGPU 1258 / 0, Wasm 1258 / 0, WebGL 410 / 0
(4 h 9 min), no failure. New: the layered PSD writer (6 tests per class; psd-tools reads every layer exactly).

**2026-11-24, release 1.1.5 (commit 61f3f76), SpawnDev.ILGPU 5.4.45: every class on every lane.** CUDA, OpenCL and Velocity 1259 / 0 each, the CPU accelerator 3433 / 0, WebGPU 1253 / 0, Wasm 1253 / 0, WebGL 410 / 0
(4 h), no failure, no GPU reset. Lossy WebP on an AMD RX 590 in Chrome WebGPU writes libwebp's bytes again (issue #2, a
WORKAROUND): all 11 lossy WebP tests pass on the card (Lore, ILGPU 5.4.45), and SpawnGen's animated WebP there equals the
OpenCL engine's file on ILGPU 5.4.46 and 5.4.48-local.2 (the code of 5.4.48).

**2026-11-23, release 1.1.4 (commit 0eb8db5), SpawnDev.ILGPU 5.4.45: every class on every lane.** CUDA, OpenCL and Velocity 1253 / 0 each, the CPU accelerator 3427 / 0, WebGPU 1247 / 0, Wasm 1247 / 0, WebGL 410 / 0
(3 h 50 min), no failure, no GPU reset. KernelLoadBatch releases the ILGPU compiler cache once per codec construction;
the WebP lossless/alpha tokeniser and the lossy transforms are faster with the same bytes; the WebGPU lane's GPU reset
(Windows TDR) was the LZ4 tests' input generator, now bounded and paced.

**2026-11-20, release 1.1.3 (commit 8017401), SpawnDev.ILGPU 5.4.42: every class on every lane.** CUDA, OpenCL and
Velocity 1245 / 0 each, the CPU accelerator 3419 / 0, WebGPU 1238 / 0, WebGL 408 / 0 (3 h 50 min). Wasm 1237 / 1 in the
sweep: the all-codecs warm-up test ran out of the page's .NET heap (as in the 1.1.2 sweep), now split by family on its
own accelerators; the Wasm class re-run is 1240 / 0. The PNG encoder writes valid files on Chrome WebGPU with an AMD RX 590
(the deflate WORKAROUND, issue #1; verified on that card by Lore).

**2026-11-20, release 1.1.2 (commit 8272d25), SpawnDev.ILGPU 5.4.41: every class on every lane.** CUDA, OpenCL and
Velocity 1244 / 0 each, the CPU accelerator 3418 / 0, WebGPU 1237 / 0, WebGL 408 / 0 (3 h 23 min,
`scripts/dev/run-release-sweep.cmd`). Wasm 1236 / 1 in the sweep: `Codecs_ConstructorsCompileNothing_WarmUpCompilesWhatTheyUse`
died at test 391 of the lane when the page's .NET heap ran out ("Garbage collector could not allocate 16384u bytes for
major heap section": the retention of accelerators across a long browser lane, open in SpawnDev.ILGPU); it passes alone,
and the Wasm class re-run is 1239 / 0. Lossy WebP is byte-identical with libwebp in all 222 method 3 / 4 cases on every
lane after the macroblock wavefront and the parallel token partition.

**2026-11-19, release 1.1.1 (commit c079547 + the test fix below), SpawnDev.ILGPU 5.4.40: every class on every lane.**
CUDA, OpenCL and Velocity 1239 / 0 each, the CPU accelerator 3413 / 0, WebGPU 1232 / 0, WebGL 408 / 0 (3 h 40 min,
`scripts/dev/run-release-sweep.cmd`). Wasm 1231 / 1 in the sweep: `Lz4FrameCompressorGpu_40MB_TwoWaves` ran out of memory
building its 40 MB input as a managed array late in the lane (a test-side fault); the large LZ4 / Snappy inputs are now
generated on the accelerator (`Lz4GenTextGpu_MatchesManagedGenerator`), and the Wasm class re-run is 1233 / 0. The lossless
WebP encoder writes the same file on every device (`WebPLosslessEncoderGpu_SameFileOnEveryDevice`, also on an RX 590).
4 skips per desktop class and 1-2 per browser class are gated or environment-only tests.

**2026-11-16 / 17, release 1.1.0 (commit 99f274a): every class on every lane.** CUDA, OpenCL and Velocity 1230 / 0
each, the CPU accelerator 3404 / 0, WebGPU 1223 / 0 and WebGL 405 / 0 on SpawnDev.ILGPU 5.4.34; Wasm 1223 / 0 on
SpawnDev.ILGPU 5.4.35-local.1 (on 5.4.34 an MP3 encode failed with "RangeError: offset is out of bounds": the Wasm
backend released a buffer disposed while work queued on it was still pending; fixed in 5.4.35). `Vp9Decode_EveryFrame`
runs in four parts so each fits its 1 h limit on Wasm (2426 / 3077 / 2273 / 3148 s); together they check all 311 files.
4 skips per desktop class and 2 per browser class are gated or environment-only tests.

**Before that, 2026-11-16, SpawnDev.ILGPU 5.4.34 (commit b15ccc0 + 5.4.34-local.2): a scoped gate, not every test on every lane.** CUDA,
OpenCL and Velocity 767 / 0 each, on the VP9, AV1, WebP, VP8, video, MDCT / IMDCT, CELT, Vorbis and MP3 tests; the CPU
accelerator's full class 3396 / 0 (9 skipped); in Chrome the full WebGPU class, the Wasm encoder set and the WebGL audio
transforms 1344 / 0. The MP3 decoder is green on CUDA. Open in that gate: `Vp9Decode_EveryFrame` on Wasm exceeds its 1 h
test limit, and 5 Opus tests skipped when Concentus picked another mode (fixed the same day: the tests force the mode,
241 / 0 / 0 skipped). A cell below dated before 11-16 was not re-run in that gate.

**Earlier, 2026-10-30, 1.0.1 on SpawnDev.ILGPU 5.4.13:** every lane re-run in full with the same counts and nothing failing:
CUDA, OpenCL and Velocity 1131 / 0, CPU 3281 / 0, WebGPU and Wasm 1150 / 0, WebGL 399 / 0. Every green cell below still
holds on 5.4.13.

Legend: **green** = the codec's suite passes on that lane; **partial** = runs, with the open items named; **open** = not
yet passing or not yet run on the current build; **n/a** = the backend cannot run it (WebGL has no atomics or scatter
stores: its Transform Feedback captures a thread's store only at the thread's own slot, so a serial stream coder, where
one thread writes a whole stream, cannot run there; such tests declare `RequiresScatterStores` and skip on WebGL).

**Fake passes before 2026-10-28 19:00:** a page whose .NET runtime died from an unhandled fatal exception (a
StackOverflowException) kept a frozen DOM, and PlaywrightMultiTest read the later rows as PASS. Fixed in 1cc7c7f (a
Blazor error gives the next test a fresh page; a test whose row did not change fails as "never ran"). Of the browser
runs behind this table, only the 10-28 WebGL video run (VP8 / VP9 rows corrected here) and the 10-27 audio refresh had
such a crash; the later 10-28 all-families runs had none.

**WebGL before 2026-10-26:** the WebGL test class threw `NotSupportedException` for every test, so every "skipped" WebGL
result before that date means "never ran". The lane now creates the real WebGL2 accelerator; the WebGL column is being
filled batch by batch.

**Velocity (the vectorized CPU backend applications get by default):** the CPU column is the ILGPU debug CPU backend,
which interprets the kernels' IL, so Velocity's code generator was never exercised until the `VelocityCodecsTests`
lane (10-26). Its first full run used the Scalar2 device by mistake (`Velocity()` registers Scalar2 first); the lane
runs Vector128, the device applications get, since 10-27. **10-27, ILGPU 5.4.7-local.11: 970 passed, 0 failed** (2181
skipped: CPU-only tests that run once in the CPU lane, browser-only overloads). The runs found four Velocity bugs,
all fixed in ILGPU: a code-generator crash in the VP9 decoder, the WebP lossy encoder's bool NOT on Scalar2, a stack
overflow of large kernels on Vector128 (every VP9 encode, AV1 encode and decode), and loop exit values mixed between
lanes (VP9 batch encode at unaligned sizes).

## Compression

| Codec | CPU | CUDA | OpenCL | WebGPU | WebGL | Wasm | Evidence |
|-------|-----|------|--------|--------|-------|------|----------|
| Shuffle filters (byte shuffle, bitshuffle) | green | green | green | green (10-26) | green (10-26) | green (10-26, ILGPU 5.4.6) | 94 fixtures from c-blosc / numcodecs and the bitshuffle library, both directions; three 16 MiB SHA-256 cases |
| LZ4 frame compress / decompress | green | green | green | green (10-26, 12 / 0) | n/a (scatter stores) | green (10-26, 12 / 0) | compressor byte-identical with liblz4 1.9.4 (29 frames up to 40 MB); 1.1.21, on Velocity so far: with liblz4 1.10.0 at every level, with dictionaries and without a frame (3124 more cases); decoder reads every liblz4 configuration (64 KB .. 4 MB blocks, linked, HC, checksums, legacy, skippable) and refuses damaged frames with the reason |
| Snappy compress / decompress (raw + framed) | green (10-26, 10 / 0) | green (10-26) | green (10-26) | green (10-26, 12 / 0) | n/a (scatter stores) | green (10-26, 12 / 0) | compressor byte-identical with the Rust snap crate (python-snappy / cramjam): 28 inputs x raw + framed up to 40 MB; decoder reads every element form (literal tags 60-63, copy-4, offsets 400 KB back), framed chunks of any size incl. stored / padding / skippable, and refuses 15 damaged streams with the reason |
| GDeflate decompress + compress (DirectStorage tile streams) | green (10-26) | green (10-26, 7 / 0) | green (10-26, 7 / 0) | green (10-26, 8 / 0) | n/a (scatter stores) | green (10-26, 8 / 0) | 1.1.21, on Velocity so far: the compressor writes the reference's bytes at levels 0 to 12 (1085 cases). 31 streams written and decoded by Microsoft's reference (built from source) at levels 1 / 6 / 9 / 12, 1 B .. 8 MB, stored / static / dynamic blocks, Deflate64 long matches and far distances; damaged streams refused with the reason. 32 lanes per tile (CUDA, RTX 4070): 4.32 GB/s on BF16 weights, 7.13 GB/s on source text (10-27, shared memory per tile 10.4 -> 3.9 KB; was 3.10 / 6.17), vs the reference CPU decoder on 31 threads 2.01 / 5.65. Compressor: 75 streams at levels 0-4 (CUDA-encoded, incl. 512 MB of BF16 weights) all decoded by the reference; level 3 within -3 .. +5 % of its level 6, BF16 weights 2.3 % smaller. Compress speed (10-27, every stage parallel, same bytes): 512 MB BF16 at 0.47 GB/s (level 1) / 4.81 GB/s (level 4, Huffman only), vs the reference on one CPU thread at level 6 0.066 |
| WeightPack (lossless tensors) | green | green | green | green (10-26, 7 / 0, ILGPU 5.4.7-local.8) | n/a (scatter stores) | green (10-26, 7 / 0) | round trips exact; every chunk inflates with .NET DeflateStream; sizes within 1 % of an optimal Huffman code per chunk. Real weights (CUDA, RTX 4070): BF16 0.676 / FP16 0.667 / FP32 0.608 of the original, unpack 8.79 GB/s (BF16, table decode + one launch per wave 10-26; was 1.2 to 1.9), pack 3.57 GB/s (BF16, parallel Huffman-only encoder 10-26: per-chunk shared histogram, prefix-summed bit offsets; byte-identical with the old encoder; was 0.12 to 0.14) |
| zlib's own streams, both ways (`DeflateEncoderGpu`, `DeflateDecoderGpu`, 1.1.21) | in test (Velocity green) | - | - | - | n/a (scatter stores) | - | 2493 files byte-identical with zlib 1.3.1: every level, strategy, window, memory level, container, dictionaries; the decoder reads 247 of 247, damaged ones refused with the reason |
| zlib / DEFLATE (+ Huffman-only level) | green | green | green | green (10-27, ILGPU 5.4.9-local.1) | n/a (scatter stores) | green (10-27) | .NET ZLibStream inflates our streams; our InflateGpu agrees; the parallel path (ParallelParse, lanes counting, EmitBlockLanes) is byte-identical with the serial ParseStep / EmitStep oracle at levels 1-4. Speed (10-27, RTX 4070, 64 MB BF16): level 1 0.40 GB/s, level 4 1.30 (default was 0.006 before the parallel parse and the automatic wave) |

## Images

| Codec | CPU | CUDA | OpenCL | WebGPU | WebGL | Wasm | Evidence |
|-------|-----|------|--------|--------|-------|------|----------|
| PNG decode / encode | green | green | green | green (10-28, 21 / 0) | n/a (scatter stores) | green (10-28, 21 / 0) | 64 decode fixtures; encoder output read by an independent host reader and by Pillow; text chunks |
| JPEG decode / encode | green | green | green | green (10-28, 18 / 0) | n/a (scatter stores) | green (10-28, 18 / 0) | decoder bit-exact with libjpeg-turbo on the fixture set (all subsamplings, progressive, restarts, CMYK / YCCK, EXIF); encoder byte-identical with libjpeg-turbo |
| WebP lossless decode | green | green | green | green (10-28; the WebPDecoderGpu family, 29 / 0, covers lossless and lossy) | n/a (scatter stores) | green (10-28, ILGPU 5.4.9-local.6: Wasm memsets are now ordered with in-flight dispatches; the second decode on a reused decoder read a half-zeroed state before) | libwebp pixels |
| WebP lossless encode (+ ALPH, animation, metadata) | green | green | green | green (10-28, 15 / 0) | n/a (scatter stores) | green (10-28, ILGPU 5.4.9-local.6) | libwebp and both our decoders decode our files to the source pixels |
| WebP lossy decode | green | green | green | green (10-28; TinyPool and metadata now inside the 30 s default) | n/a (scatter stores) | see WebP lossless decode (same decoder family) | 168 fixtures bit-exact with libwebp |
| WebP lossy encode | green | green | green | green (10-28, ILGPU 5.4.9-local.4) | n/a (scatter stores) | green (10-28) | byte-identical with libwebp, 222 fixtures (methods 3 / 4); the RD loop was split into stage kernels for browser shader compilers (10-25) |
| WebP lossy encode with alpha | green | green | green (10-27) | green (10-28) | n/a (scatter stores) | green (10-28) | VP8 chunk byte-identical with libwebp, alpha exact (libwebp and our decoder), 145 fixtures |
| WebP lossy animation encode, ICC / EXIF / XMP on stills | green (11-08) | green (11-08, 10 / 0) | green (11-08, 10 / 0) | green (11-08, 8 / 0) | n/a (scatter stores) | green (11-08, 8 / 0) | 26 fixtures against Pillow 13 / libwebp 1.6.0: 19 byte-identical, 7 identical except the ALPH chunks; Intra4, Intra16 and UV mode decisions parallel since 11-15 / 16 (same bytes) |
| GIF decode / encode | green | green | green | green (10-28, 21 / 0; the slow fixture tests now inside the default) | n/a (scatter stores) | green (10-28, ILGPU 5.4.9-local.6: the next frame's histogram was zeroed under the previous frame's kernels, so a count read 0 and Wasm trapped on the division) | Pillow decodes our files to the same pixels; quantizer PSNR vs Pillow |
| PSD layered writer | green (11-25, also Velocity) | green (11-25) | green (11-25) | green (11-25) | n/a (scatter stores) | green (11-25) | psd-tools: layer pixels, names, rectangles, opacity, visibility, blend keys and merged image; a C# reader (written from the spec) decodes the whole file in the tests; red checks on the writer |
| BMP decode / encode | green | green | green | green (10-28, 19 / 0) | green (10-28, 12 / 0; header and alpha scans as gathers); RLE refused (scatter stores) | green (10-28, 19 / 0) | Pillow |

## Textures

| Codec | CPU | CUDA | OpenCL | WebGPU | WebGL | Wasm | Evidence |
|-------|-----|------|--------|--------|-------|------|----------|
| BCn decode (BC1, BC3, BC4, BC5, BC7) | green (10-27, also Velocity) | green | green | green | green | green | 29 fixtures bit-exact with the reference decoders (texture2ddecoder, cross-checked with Pillow): reference-encoder blocks (etcpak, bc7enc per mode) over a real frame and an RGBA picture, random blocks (every BC7 mode, partition, rotation, the reserved mode), partial edge blocks. Spec choices where the references disagree: BC3 colour always 4-colour, BC1 3-colour index 3 = (0,0,0,0), BC7 reserved mode = (0,0,0,0) |
| BCn encode BC1, BC3, BC4, BC5 | green (10-27, also Velocity) | green | green | green | green | green | 19 fixtures byte-identical with etcpak 0.9.15 (the portable paths its Windows wheel runs; ported, BSD 3-clause in NOTICE.md): a real frame at two widths, an RGBA picture, noise, flat / nearly flat blocks. Sizes that are not a multiple of 4 repeat the edge pixels |
| BCn encode BC7 | green (10-27, also Velocity) | green | green | green | green | green | port of bc7enc (MIT, NOTICE.md), 9 fixtures / 8435 blocks byte-identical on CPU, Velocity and Wasm. On the GPUs 94.5 to 98.97 % of the blocks were the same up to 1.1.20; since 1.1.21 all have to be (every float step rounded as IEEE 754 says: in test). ILGPU 5.4.9-local.3 fixed WebGL (unsigned 64-bit compares) and worked around an NVIDIA D3D12 driver miscompile on WebGPU (local.2). Speed 2048x2048 (RTX 4070, 1.1.20): CUDA 384 (424 at O2), OpenCL 655 Mpixel/s; bc7enc on one CPU thread 2.2 |
| BCn encode BC7 with bc7enc's settings (1.1.21) | green (2026-12-24, also Velocity) | - | - | - | - | - | 140 cases with bc7enc's own blocks (every uber level, both error measures, each setting alone, choices of modes and partitions, mixtures), required to be the same on every backend; the kernels, translated to C++, gave bc7enc's blocks in 316,000 of 316,000 random ones, also with a division and a square root that are off by up to 6 units in the last place |
| BCn encode BC7 with all eight modes (1.1.21) | Velocity green (2026-12-24), CPU in test | - | - | - | - | - | 164 cases with bc7e's own blocks (its presets for pictures and data, each mode and each setting alone, mixtures), required to be the same on every backend; the kernels, translated to C++, gave bc7e's blocks in 334,200 of 334,200 random ones, also with a division and a square root that are off by some units in the last place |
| BCn rate-distortion (1.1.21) | in test | - | - | - | - | - | 149 cases with bc7enc_rdo's own blocks (BC1, BC3, BC4, BC5, BC7: lambdas, each setting alone, mixtures), required to be the same on every backend; BC2, the signed formats and BC1 with alpha are held against BC3 and against limits of size and error; the kernels, translated to C++, gave bc7enc_rdo's blocks for all of about 440,000 random blocks and 16,000 pictures with flat areas |
| BCn encode BC1 to BC5 at rgbcx's levels 0 to 18 (1.1.21) | Velocity green (2026-12-24) | - | - | - | - | - | 173 cases with rgbcx's own blocks (every level, interpolation, three colours, transparent black, channel radius and kind), required to be the same on every backend |
| BC6H, BC2, BC4 / BC5 signed, BC1 with transparency, both ways (1.1.21) | in test | - | - | - | - | - | decode: 10 fixtures equal to DirectXTex's texconv (all 14 BC6H modes and the reserved ones, unsigned and signed; checked with Pillow, whose signed BC6H lacks a sign extension); BC6H encode: closer than DirectXTex's encoder on six pictures (0.4 to 1.6 dB in the Python port of the kernels), flat blocks exact |

## Video

| Codec | CPU | CUDA | OpenCL | WebGPU | WebGL | Wasm | Evidence |
|-------|-----|------|--------|--------|-------|------|----------|
| VP8 keyframe encode | green | green (10-23) | green | green (10-29, ILGPU 5.4.11; the entropy step was split 10-26) | n/a for the frame-level coders (serial stream coders: 416 / 159 / 184 transform-feedback outputs, WebGL captures 120); the building blocks (transforms, predictors, bool and coefficient coders) green (10-28, ILGPU 5.4.11-local.2) | green (10-28, ILGPU 5.4.11-local.1: a view's Length was 0 inside non-inlined helpers on Wasm) | ffmpeg decodes our frames; bit-exact with the CPU reference encoder |
| VP8 full keyframe decode | green | green (10-25) | green | green (10-28) | n/a (serial decoder: the full and the older decoder step kernels need scatter stores; the older one is refused at 159 transform-feedback outputs, WebGL captures 120) | green (10-28, ILGPU 5.4.11-local.4: the older decoder path read stream bytes sign-extended inside helpers on Wasm) | 182 files, identical planes to ffmpeg; one CUDA failure in 24 runs on 10-25 traced to an unpinned host copy, fixed in ILGPU 5.4.5 |
| VP9 keyframe encode / decode | green | green (10-23) | green | green (10-29, ILGPU 5.4.11, 267 / 0; video lane 468 / 0) with one **workaround**: a drain after each wavefront group-kernel slice (see Notes, VP9 WebGPU device hang) | n/a for the frame encoder and decoder (serial coders; batch wavefront 561 transform-feedback outputs, WebGL captures 120); the building blocks (transforms, predictors, coefficient coders) green (10-28) | green (10-28, ILGPU 5.4.11-local.1) | ffmpeg / CPU reference |
| AV1 keyframe encode / decode | green | green (10-23) | green | green (10-28, all 144 AV1 tests) | n/a for the frame step kernels (972 transform-feedback outputs, WebGL captures 120; restructure planned, PLAN-Oversized-Kernels.md); transforms and the rest green (10-28, 93 / 0, ILGPU 5.4.11-local.2) | green (10-28, all 144 AV1 tests) | libdav1d decodes our frames; CPU reference. Since 11-13: any picture size, tiles coded in parallel (CUDA 1080p 13.3 -> 7.8 ms per keyframe), the sequence header signals the AV1 level and tier the stream conforms to; in the 11-16 gate on CUDA, OpenCL, Velocity and the full WebGPU class |
| VP9 inter-frame encode (`Vp9EncoderGpu`) | green (CPU accelerator, 11-12) | green (11-13: 1080p q40 key frame 43 ms, inter frame 22 ms; 11-16 gate) | green (11-16 gate) | green (11-16, full class) | n/a (serial coders) | not recorded | every frame of the test clips decodes (Vp9DecoderGpu and ffmpeg 8.1) to the encoder's reconstruction byte for byte; the parallel entropy path is byte-identical with the serial walkers; tiles checked by Vp9DecoderGpu and FFmpeg on five grids up to 4 x 4 |
| VP9 full decode (`Vp9DecoderGpu`) | green (11-08: 303 libvpx conformance vectors and 6 ComfyUI files bit for bit, 5112 frames before and after the loop filter) | green (11-09: `Vp9Decode_EveryFrame` 311 files == libvpx) | green (11-09: 332 public-API pictures) | green (11-11: EveryFrame 311 files bit-exact; full class 1344 / 0 on 11-16) | n/a (the full-decoder tests are fenced on WebGL) | open: `Vp9Decode_EveryFrame` exceeds its 1 h test limit | libvpx v1.17.0 built from source with stage hooks. Loop filter, 1080p ms per frame, after the parallel mask pass and the horizontal-edge plan: CUDA 4.27 -> 2.0, Velocity Vector128 735 -> ~325, Vector256 ~205; CPU accelerator 891 -> 190 with 5.4.34 |
| ComfyUI video I/O (`Yuv420ToRgb16Gpu`, `WebMVideoLoaderGpu`, `VideoFileEncoderGpu`) | green (11-12) | green (11-12) | not recorded | green (11-12) | n/a | not recorded | all 108 frames of three ComfyUI-written VP9 files bit-exact with ComfyUI's own tensors; encode to load round trip; Mp4Writer / WebMWriter output checked below |
| MP4 / WebM writers (`Mp4Writer`, `WebMWriter`) | green (CPU-only tests, 11-08 / 11-12) | n/a (host code) | n/a (host code) | n/a (host code) | n/a (host code) | n/a (host code) | byte-identical with `ffmpeg -c copy -fflags +bitexact`: 10 MP4 fixtures (AV1, VP9, Opus) and 21 WebM fixtures |

## Audio

| Codec | CPU | CUDA | OpenCL | WebGPU | WebGL | Wasm | Evidence |
|-------|-----|------|--------|--------|-------|------|----------|
| Vorbis decode | green | green (10-25) | green | green (10-28; Vorbis family 59 / 0, the rest gated or CPU-only) | green (10-28, Vorbis family 186 / 0) | green (10-28, Vorbis family 188 / 0) | six real libvorbis streams within 1e-4 of libvorbis (observed 7.5e-7) |
| Vorbis encode, all of libvorbis (`OggVorbisEncoder`, `VorbisEncoderGpu`) | green (12-23; also Velocity) | green (12-23) | not run yet | not run yet | not run yet | not run yet | **libvorbis 1.3.7** (built from source; TestData/VorbisEnc, scripts/audio/make_vorbis_encoder_fixtures.py): 88 cases, every packet byte equal (quality -1 to 10, 8 to 192 kHz, 1 to 8 channels, average and held bitrates, short sounds); the files load again |
| Vorbis encode, first version (`VorbisAudioEncoderGpu`, obsolete) | green | green | green | green (10-28, 12 / 0) | green (10-28, 17 / 0) | green (10-28, 17 / 0) | round trip through our decoders and ffmpeg |
| FLAC v1 (`EncodeStreamAsync` verbatim streams) | green | green | green | green (10-28, 63 / 0) | green (10-28, 11 / 0; the serial coders gated) | green (10-28, 245 / 0) | round trip; ffmpeg reads our files |
| FLAC encoder's further settings and metadata blocks, and its new analysis (1.1.21) | green (12-24, Velocity too) | not run yet | not run yet | not run yet | not run yet | not run yet | libFLAC 1.5.0 decodes 125 files of ours, seeks in them and accepts their blocks; the blocks are equal to its own byte for byte |
| FLAC encode (clean-room, levels 0..8) and full decode | green (11-08: encoder 65 FFmpeg fixtures lossless, metadata equal, frames 0.80 to 1.00 x FFmpeg's; decoder 30 fixtures) | green (11-09: the encoder writes the same file as the CPU) | green (11-09: same) | green (11-16, full class) | not recorded | not recorded | libFLAC decodes our files to the source samples; the decoder equals the source on every fixture and checks the MD5 (decoder: CPU accelerator, 11-08) |
| MP3 encode / decode | green (11-08: decoder bit-exact with minimp3 on 21 fixtures; encoder + decoder tests 13 / 13) | green (11-16 gate) | green (11-16 gate) | green (11-16, full class) | not recorded | not recorded | FFmpeg decodes every encoder file without errors and gaplessly (exact input length), SNR 37 to 64 dB on test tones (CBR); decoder 114 to 125 dB SNR against FFmpeg 8.1 |
| Opus decode on the accelerator (OpusDecoderGpu) | green (10-29; also Velocity) | green (10-29, ILGPU 5.4.12-local.8) | green (10-29, ILGPU 5.4.12-local.8) | green (10-29, ILGPU 5.4.12-local.9, full lane 1150 / 0) | n/a (serial stream coders) | green (10-29, full lane 1150 / 0) | **libopus 1.5.2** (fixed point, built from source; TestData/Opus, scripts/audio/make_opus_fixtures.py): all 21 streams equal libopus on every packet, PCM and final range: SILK (losses / PLC, comfort noise, DTX, FEC, stereo / mono and bandwidth switches, 10..60 ms), CELT-only (2.5 / 5 / 10 / 20 ms, mono / stereo, 12..128 kb/s, transients, losses), hybrid (SWB / FB, 10 / 20 ms, losses) and a SILK / hybrid / CELT switching stream (redundancy frames, transitions). CELT decoder: Data |
| Opus encode on the accelerator (OpusEncoderGpu, CELT-only) | green (10-29, 98 / 0; also Velocity 98 / 0) | green (10-29, ILGPU 5.4.12-local.8) | green (10-29, ILGPU 5.4.12-local.8) | green (10-29, ILGPU 5.4.12-local.9: the 4 CELT stage kernels compile in Chrome, the 49 libopus streams 59 s) | n/a (serial stream coders) | green (10-29, full lane 1150 / 0) | **libopus 1.5.2** (fixed point; TestData/OpusEnc, scripts/audio/make_opus_encoder_fixtures.py): 49 streams, every packet byte and final range equal (2.5..120 ms, CBR / VBR / CVBR, complexity 0..9, 8..48 kHz, VOIP / low delay, forced mono, too-small packets); plus the Opus layer alone against the recorded input and CTLs of every libopus CELT call. CELT encoder: Data |
| Opus encode, every mode (SILK, hybrid, CELT by the automatic choice, in-band FEC, DTX, complexity 0 to 10 with the analysis; multistream) | Velocity green (12-24) | green (12-24, 118 + 5 tests) | open (waits for the RX 590's driver) | green (12-24, ILGPU 5.4.97-local.5, 118 + 5 tests) | n/a (serial stream coders) | open | **libopus 1.5.2** (fixed point; scripts/audio/make_opus_speech_encoder_fixtures.py): every packet and final range equal; `Plans/PLAN-Opus-SILK-Encoder.md` |
| Opus CELT / range coder GPU parts | green | green | green | green (10-28, Opus 7 / 0, CELT 10 / 0) | green (10-28, Opus 75 / 0, CELT 10 / 0) | green (10-28, Opus 77 / 0, CELT 17 / 0) | Concentus |
| SILK GPU primitives | green | green (10-25) | green | green (10-28, 139 / 0) | green (10-28, 202 / 0) | green (10-28, 202 / 0) | Concentus |

## Notes

- **Closed in the 1.1.0 gate:** `Vp9Decode_EveryFrame` on Wasm exceeded its 1 h test limit as one test; it runs as four
  parts now, each within its hour. The 5 Opus tests that skipped when Concentus picked another mode force the mode they
  need and run.
- **VP9 WebGPU device hang (the decoder trigger is fixed; the encoder's drain workaround stays, TJ-approved 2026-10-29).** In Chrome WebGPU (D3D12, NVIDIA RTX
  4070), a `Vp9EntropyStepKernel` queued while `Vp9EncodeWavefrontGroupKernel` (the single-dispatch barrier kernel of the
  batch encode) still runs leaves the device in a state where a LATER launch (the next encoder's first
  `Vp9EncodeWavefrontBatchKernel`) dies with DXGI_ERROR_DEVICE_HUNG. Found with Data by 9 pair-run probes (2026-10-28):
  dispatch batching, single pass, the shader caches and the compile path change nothing; one drain after the group
  kernel, or before the entropy step, prevents it. A hand-built WebGPU repro did not hang, but Data's replay of the
  recorded WebGPU calls of the failing page DOES hang in a fresh Chrome with no ILGPU (2 of 2, 2026-10-29), so the fault is
  below ILGPU (Dawn D3D12 or the NVIDIA driver). Minimal so far: one 64x64 single-frame encode's submit, then the batch
  group kernel + one entropy step (both required), then one 1-workgroup `Vp9EncodeWavefrontBatchKernel` dispatch. Workaround: `SynchronizeAsync` after each group-kernel slice in
  `Vp9FrameSequentialEncodeKernel.TryRunBatchSingleDispatchAsync` (`// WORKAROUND:`). Upstream report drafted with a reduced trace that still hangs (SpawnDev.ILGPU
  Plans/webgpu-d3d12-device-hung-trace-replay-upstream-report.md, attachment _upstream_reports/vp9-webgpu-device-hung.zip);
  TJ files it. The drain comes out once the cause is fixed. Regression test:
  WebGPU `Batch_ArrayViewOverload` then `Batch_Unaligned` in one page (the order the suite runs them).
  - 2026-11-10, a second trigger: `Vp9DecoderGpu_DecodesOwnKeyframeEncoder_LikeKeyframeDecoder` on WebGPU (fenced as
    GiantShader until now; lifted locally for a watched run). Case 1 (64x64 q30: encode, the old keyframe decoder, the
    full `Vp9DecoderGpu`, each followed by a wait) passes; case 2's encode (64x64 q120) dies with
    DXGI_ERROR_DEVICE_HUNG, reproduced 3 of 3. Last dispatches: `Vp9EncodeWavefrontBatchKernel` [1x1x1, group 64] x4,
    `Vp9EntropyStepKernel` x2, the uncompressed-header emit, `Vp9AssembleKernel`. The encoder alone (q 1..200,
    Batch tests, 128x128 self-consistency) and the old decoder alone pass on WebGPU; the test passes on Velocity and
    CUDA. The full decoder runs group-barrier kernels (loop-filter wavefront, intra wavefront) with work queued behind
    them, the same pattern as the original trigger. The test stays fenced on WebGPU; every other VP9 decoder test
    passes on WebGPU (EveryFrame 311 files bit-exact, PublicApi, WebMAlpha, TypedArrayOverloads).
    - Data's replay of this trace (855 WebGPU calls) hangs in a fresh Chrome without ILGPU too (2 of 2): below ILGPU.
    - TJ-approved trial (2026-11-10, ILGPU 5.4.25): a drain after the decoder's loop filter does NOT prevent it, and
      the test already waits after every step, so the GPU is idle between the decode and the next encode. Without the
      obsolete keyframe decoder it still hangs; with the encodes alone it passes. So a full `Vp9DecoderGpu` decode
      leaves something that a later encoder dispatch hangs on, and draining does not clear it. The drain was not
      adopted.
    - Root cause narrowed (Data's replay bisection, 2026-11-11, fresh Chrome, no app code): the decoder's
      `ParseKernel` (one long single-thread dispatch, about 130 ms on this dense keyframe) followed by ANY dispatch in
      the same submit poisons the device: with `IntraWaveKernel` replaced by a synthetic spin (no codec code, even 1e3
      iterations) it still hangs at the next encoder kernel; a short parse or nothing after it in that submit
      survives. Not out-of-bounds (a bounds-asserted CPU run is clean; clamping all 1,147 WGSL storage indices
      still hangs), not a pass boundary (Parse and IntraWave already sit in separate passes). Suspect: WDDM
      preemption of the long dispatch.
    - Workaround tested (TJ OK'd testing): on WebGPU, `SynchronizeAsync` right after the parse (ends the submit). The
      own-encoder test passes 2/2 (was 5/5 DEVICE_HUNG); WebGPU EveryFrame bit-exact (311 files), about +5% time.
      Adopted 2026-11-11 (TJ approved; `// WORKAROUND:` in Vp9DecodePipeline).
    - ROOT CAUSE and FIX (2026-11-11): not the parse's length (Data's 376 ms synthetic spin without arrays + a
      dispatch stays alive, and the hanging case is a single superblock, so shorter launches could not help) but
      ParseKernel's 6.5 KB dynamically indexed function-scope array (`LocalMemory`; WGSL `var v : array<i32, 1592>`
      plus `array<i32, 64>`, which DXC makes an indexable temp / scratch). Live: parse state moved to the device
      work buffer, no parse wait: own-encoder test 3/3 pass; same build with the original array: DEVICE_HUNG 1/1.
      Codec-free (Data's replay): a synthetic one-thread loop with the same two arrays, then a trivial dispatch:
      lost; the same loop with nothing after it, or a 377 ms loop without arrays: alive. FIX: the parse thread's
      state lives in the work buffer (`Vp9PLocal`), the parse wait WORKAROUND is removed. Tile parse ms/frame
      unchanged (CUDA 14.8, Velocity V256 3.3, V128 3.2, CPU accelerator 2.8; interleaved A/B, bit-exact); all 281
      VP9 WebGPU tests pass, EveryFrame bit-exact on every file on WebGPU and CUDA.
    - Case 1 (the encoder's group-kernel drain above) has the same ingredients (Vp9EncodeWavefrontGroupKernel /
      BatchKernel: five 256-entry function-scope arrays per thread), but it no longer reproduces: with the drain
      removed and the original arrays, the two Batch tests alone pass 2/2 and the full VP9 WebGPU filter 281/281
      (2026-11-11). A device-scratch version of those arrays passes everything (output identical, CUDA encode about
      0.5-0.8% slower) but is not committed without a reproduction to prove it; the drain stays.
    - WebGPU GiantShader fence lifted 2026-11-11: the full WebGPU lane (fence off, ILGPU 5.4.28-local.1) passed 1188/1188
      in 50 min, all 6 VP9 decoder tests included, GPU process peak 2.27 GB under the watchdog. WebGL keeps the fence.

- **ILGPU 5.4.6-local.2** (2026-10-26): integer divisions no longer hoisted out of their guards (Wasm traps), WebGL sends a
  program's GLSL once (not per dispatch) and refuses kernels over the device's Transform Feedback varying limit at load,
  SpawnJS 3.0.5-local.1 (geometric message growth: the WebGL out-of-memory).
- **ILGPU 5.4.5** (released 2026-10-25; this repo is on 5.4.35 now) carries the fixes the browser lanes needed: WGSL loop back-edge moves
  (the lossless WebP encode hang), sub-view `.Length` (VP8 / VP9 kernels failed WGSL validation; WebGL silently used the
  whole buffer's length), WebGL inner-loop exits, struct-parameter bindings, pinned host copies, and an O(N^2) memory
  peak in the WGSL generator.
- **Oversized kernels** are tracked in [Plans/PLAN-Oversized-Kernels.md](../Plans/PLAN-Oversized-Kernels.md): nine kernels
  over the browser compile budget, the split strategy, and the finding that the cost comes from unrolled loop nests.
- Before 2026-10-25 the **PlaywrightMultiTest** browser runner reported fake passes for every test after a page's .NET
  runtime died. The browser results above come from runs on the fixed runner (2026-10-25) unless marked otherwise.

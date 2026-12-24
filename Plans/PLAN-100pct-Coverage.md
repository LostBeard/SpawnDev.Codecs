# PLAN: 100% coverage of every supported codec

TJ, 2026-12-08 and 2026-12-14: a codec is done only when it matches its reference implementation (libvpx, libaom/dav1d,
libwebp, libopus, ...) for every feature and option the reference has, encoder and decoder, byte for byte where the
reference is deterministic. Consumer requests (SpawnGen) set the ORDER, never the finish line. A full Codecs PMT sweep is
~4 h: test what a change affects, full sweep before a stable.

Gap survey 2026-12-14 (master ea6d2ca3). Evidence is file:line in the library; re-check before relying on a line number.

## Video

| Codec | Decoder | Encoder |
|---|---|---|
| VP8 | `Vp8DecoderGpu` (2026-12-14): key + inter frames, every libvpx feature; all 62 libvpx VP8 vectors bit-exact. DONE. | `Vp8KeyframeEncoderGpu`: keyframes, DC_PRED only, no segmentation, 1 partition, no loop filter, default probs, no rate control. |
| VP9 | `Vp9DecoderGpu`: profile 0 complete (303 libvpx vectors bit-exact). **Profiles 1-3 missing** (4:4:4 / 4:2:2 / 4:4:0, 10/12-bit); the header reader parses them, nothing downstream handles them. | `Vp9EncoderGpu`: key + P frames, LAST ref only, EightTap only, no high-precision MV, no loop filter, no segmentation, DC-only 16x16 keyframes, no intra blocks in inter frames, no golden/altref, no lossless, width cap 4096, no rate control; known keyframe compressed-header bit-count bug (PLAN-VP9-Encoder-Inter-Frames.md). |
| AV1 | `Av1KeyframeDecoderGpu`: **raw tile bytes of our own encoder only** (no OBU parsing, multiples of 64, fixed SPLIT-to-16x16 walker, keyframes). Cannot decode real AV1 files. | `Av1KeyframeEncoderGpu`: 8-bit 4:2:0 keyframes, DC prediction, 16x16, no loop filter / CDEF / restoration, fixed quantizer. |

## Images

| Codec | Decoder | Encoder |
|---|---|---|
| WebP | complete (VP8L, VP8, ALPH, animation, metadata) | lossy: one token partition only; libwebp settings not exposed (segments, sns_strength, filter_sharpness/type, autofilter, target_size/PSNR, pass, preprocessing, sharp_yuv, partition_limit). Default lossless coder not byte-exact (the `Method` path is). |
| PNG | APNG: default image only | no Adam7 output, no palette reduction / 1-2-4-bit output, no APNG, zlib levels 1-4 only |
| JPEG | no arithmetic coding, lossless (SOF3), hierarchical, DNL, 12-bit | no arithmetic, 12-bit, CMYK, custom quant tables |
| GIF | complete | interlaced output: unknown |
| BMP | BI_JPEG / BI_PNG rejected; RLE refused on WebGL | no RLE, no 1/4/16-bit output |
| PSD | no reader | v1 RGB 8-bit RLE only: no PSB, 16/32-bit, CMYK, masks |
| BCn | BC2, BC6H missing | BC2, BC6H missing; bc7enc default settings only; ETC2/ASTC later |

## Audio

| Codec | Decoder | Encoder |
|---|---|---|
| Opus | Every option of libopus 1.5.2 without its neural nets (deep PLC, DRED, OSCE; off unless it is built with them): in-band FEC (`decode_fec`), phase inversion off, reset and the projection decoder (family 3) are of 2026-12-23 and pass on the CPU (Velocity), other backends to come | CELT only in what passes. SILK, hybrid, FEC and DTX compile and are under test, the complexity-10 analysis is written (`PLAN-Opus-SILK-Encoder.md`). The multistream encoder (surround, ambisonics, matrix, any layout) and files with more than two channels (Ogg, MP4, WebM) are of 2026-12-23 and pass on the CPU (Velocity), other backends to come |
| Vorbis | floor type 0 unsupported | all of libvorbis 1.3.7 (`VorbisEncoderGpu`, 2026-12-23), byte for byte on Velocity and CUDA; other backends to come |
| FLAC | complete | 4-24 bit only; not byte-identical with libFLAC |
| MP3 | Layer III only; files >= 2 GB rejected | no mixed blocks, intensity stereo, scfsi, preflag, VBR reservoir (PLAN-MP3.md, check current) |
| Sound files | `AudioLoaderGpu` (Ogg, MP3, FLAC, WAV, Wave64, AIFF, AU, WebM, Matroska, MP4) is of 2026-12-23 and passes on the CPU (Velocity), other backends to come. Missing: ADPCM (IMA, Microsoft), CAF, raw AAC (ADTS), FLAC in Ogg from before 1.1.1 | `OggOpusEncoder`, `Mp3EncoderGpu`, `FlacEncoderGpu`, `OggVorbisEncoder` write whole files; WAV and AIFF only host-side in References; no FLAC into Ogg, no Vorbis into WebM or Matroska |

## Compression

| Codec | Decompress | Compress |
|---|---|---|
| zlib/DEFLATE | preset dictionary refused | levels 1-4 + Huffman-only; not byte-identical with zlib |
| LZ4 | complete | fast levels, independent 64 KB blocks only: no HC, linked blocks, other block sizes |
| GDeflate | complete | levels 0-4 (reference 1-12) |
| Snappy, shuffle/bitshuffle | complete | complete |

## Order (most user-visible first)

1. ~~VP8 inter-frame decoder~~ DONE 2026-12-14 (`Vp8DecoderGpu`, 62 libvpx vectors, MD5 per frame).
2. **AV1 decoder**: OBU parsing, real files (ComfyUI AV1 SaveVideo), every tool; oracle libaom / dav1d + Argon/AV1
   conformance streams.
3. **VP9 decoder profiles 1-3** (libvpx vp91/vp92/vp93 vectors).
4. Video encoders: AV1 and VP9 toolsets, VP8 encoder (all modes, inter frames), rate control in all three.
5. Opus SILK/hybrid encoder (done); Vorbis encoder (done); MP3 encoder features.
6. JPEG decode modes; PNG APNG + low-bit output; WebP lossy partitions + options; BCn BC2/BC6H; PSD; compression levels.

Test coverage note: only the VP9 decoder runs reference conformance vectors today. Every item above lands with the
reference's own vectors or a byte-exact oracle comparison, not a round trip through our own code.

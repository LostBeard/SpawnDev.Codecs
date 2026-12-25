# PLAN: 100% coverage of every supported codec

TJ, 2026-12-08 and 2026-12-14: a codec is done only when it matches its reference implementation (libvpx, libaom/dav1d,
libwebp, libopus, ...) for every feature and option the reference has, encoder and decoder, byte for byte where the
reference is deterministic. Consumer requests (SpawnGen) set the ORDER, never the finish line. A full Codecs PMT sweep is
~4 h: test what a change affects, full sweep before a stable.

Where the tests stand (2026-12-25): everything below that says it is right on Velocity or that GPUs are to come has passed in Chrome on WebGPU, too: 1763 tests in six
parts, none of them failing but two whose own checks were out of date. CUDA has run the greater part. Still to run: the rest of CUDA, OpenCL, WebGL and Wasm.

Gap survey 2026-12-14 (master ea6d2ca3). Evidence is file:line in the library; re-check before relying on a line number.

## Video

| Codec | Decoder | Encoder |
|---|---|---|
| VP8 | complete (`Vp8DecoderGpu`): key and inter frames, every libvpx feature, all 62 libvpx vectors bit-exact | key and inter frames, every intra and inter mode, golden and altref, segments, 1 to 8 token partitions, both loop filters with their deltas, quantizer deltas, the four versions. the scaling hints (`DisplaySize`, part128, right on Velocity 2026-12-24). The clamping type stays 0, as libvpx always writes it |
| VP9 | complete: every profile, 8, 10 and 12 bits, every chroma format; all libvpx vectors bit-exact | (`PLAN-VP9-Encoder-Inter-Frames.md`) key, inter and intra-only frames, every block size from 4x4 to 64x64 for inter and intra blocks, transforms from 4x4 to 32x32, all intra modes, LAST, golden, altref and pairs of them (their two vectors searched together), the three filters, vectors in eighths, segments, loop filter, lossless, all profiles, backward and forward adaptation. The newest parts are not run in the browsers yet. Frames of several sizes, predicted from each other. To come: hidden frames averaged with their neighbours (libvpx's ARNR filter) |
| AV1 | complete: every tool, 8 and 10 bits against libaom's 242 vectors, 12 bits and every chroma format against dav1d; faults with palettes found on 2026-12-23, fixes under test; quantizer matrices, which none of the vectors has, were read and not used until 2026-12-25 (25 files against dav1d now). Every field of the frame header is used since (checked by a script over the sources) | (`PLAN-Encoders-Full-Coverage.md`) key and inter frames, every intra mode with angles, chroma from luma, filter intra, palettes, blocks down to 4x4, loop filter, CDEF, loop restoration, adapting probabilities, tiles, levels. Vectors in eighths and a filter for each block. Files with 10 and 12 bits, named colours, without colour, 4:4:4, RGB, 4:2:2 and lossless: right on Velocity (2026-12-24). Since 2026-12-25 files also have a second reference, every transform type for inter and intra blocks, blocks of 16x8 and 8x16, luma transforms smaller than their inter block, vectors predicted from earlier frames', a filter for each direction, intra blocks of 32x32, luma transforms smaller than their intra block, and film grain by ISO sensitivity or table or found in the film's own noise, which is taken out. As options that files do not have, right on Velocity: the mean of two references, also weighted by distance or divided by a mask, OBMC, warped motion, hidden frames in up to five levels with order hints and skip_mode and a noise filter, several CDEF strengths a frame, choices by transformed differences, intra blocks of 16x4, 4x16, 8x4 and 4x8, positions of 16x16 divided into three intra blocks (AB partitions), global motion (turned and scaled, or any six numbers), both vectors of a pair searched together. The loop filter's sharpness, deltas and a level for each direction and chroma plane, quantizer offsets by plane, quantizer matrices, segments with a quantizer and filter levels by a map or by activity, also with a reference of their own or standing still, their map coded against the last frame's, and a quantizer and filter levels for each superblock (delta_q, delta_lf), error-resilient frames, frames whose end nobody needs (disable_frame_end_update_cdf), intra-only and switch frames, temporal layers, the render size, super-resolution and frames of several sizes: written 2026-12-25. Written, not tested through: inter blocks of 8x4, 4x8, 4x4, 16x4 and 4x16. Missing: inter-intra, blocks of 32x16 and 16x32 and with them the AB partitions of 32x32, intra blocks of 64x64, blocks of 8x32 and longer, intra block copy, transforms of 64x64 with 4:4:4 and 4:2:2, several transforms in a narrow inter block, superblocks of 128x128 |

All three encoders in files: one quantizer, a bitrate in one or two passes, a player's buffer (R1 to R4 of `PLAN-Encoders-Full-Coverage.md`, written 2026-12-23, not run on every backend yet). Missing: a crf that gives libvpx's and libaom's quality (R5).

## Images

| Codec | Decoder | Encoder |
|---|---|---|
| WebP | complete (VP8L, VP8, ALPH, animation, metadata) | lossy: every libwebp setting (part106, right on Velocity: 1500 of 1500 files are libwebp's). Default lossless coder not byte-exact (the `Method` path is). |
| PNG | complete, animations (APNG) too: right on Velocity (2026-12-24), GPUs to come | every colour type, depth, Adam7, metadata chunks, APNG: right on Velocity (2026-12-24), GPUs to come; colour reduction to a palette with dithering (part101, right on Velocity and the CPU 2026-12-24); zlib's own streams at every setting (part108, `PngEncodeOptions.Zlib`, right on Velocity) |
| JPEG | arithmetic coding, lossless (SOF3), 12-bit, DNL, missing standard tables: match libjpeg-turbo on CPU and Velocity (2026-12-24), GPUs to follow. Missing: hierarchical and lossless-arithmetic files (libjpeg-turbo reads neither, no reference at hand). Metadata (ICC, EXIF, XMP, Photoshop / IPTC, comments, any segment): the same. Speed: files without restart markers are decoded on many threads (self-synchronizing parts, 2026-12-24, the pixels and refusals of one thread on CPU and Velocity, times on GPUs to follow); progressive refinement scans still one thread per scan | all of libjpeg-turbo's options: 147 of 147 reference files byte-identical on Velocity (2026-12-24), GPUs to follow. Left out on purpose: the fast and float transforms (less exact). Speed: all Huffman scans of 512 blocks and more a segment by many threads (lengths first, then every code at its place, progressive scans with their runs too; 2026-12-24, 149 files byte for byte on Velocity and the CPU, the GPUs to follow) |
| AVIF | stills, alpha, grids, layers, sequences, every depth and chroma format: right on Velocity (2026-12-24), GPUs to come. Gain maps applied, constant luminance and ICtCp, 16 bits (`sato`): right on Velocity and the CPU. Every matrix of H.273, 11 and 15 since 2026-12-25 | stills and animations, 4:2:0 and 4:0:0 with 8 bits, alpha, orientation, ICC / EXIF / XMP: right on Velocity (2026-12-24; ffmpeg and libavif show the same pictures), GPUs to come. 4:4:4, 10 and 12 bits, 16 bits (`sato`), lossless, grids and gain maps: right on Velocity. Layers written, under test; 4:2:2 written, not run yet |
| GIF | complete | complete: k-means palettes (part101, right on Velocity and the CPU 2026-12-24), interlaced output and frames that are only the changed rectangle (part103, right on Velocity and the CPU 2026-12-24) |
| BMP | complete: OS/2 2.x, RLE24, Huffman, 2 and 64 bits, BI_JPEG / BI_PNG, ICC and resolution, the whole BMP Suite (part127, 2026-12-24: Velocity and CPU, other backends to come); RLE and Huffman refused on WebGL | every layout, RLE4 / RLE8, top-down, resolution, ICC (part102, right on Velocity and the CPU 2026-12-24) |
| PSD | PSD and PSB, every depth, colour mode, compression, layers, masks, channels, metadata (part104: psd-tools reads the same from 647 of its test files). Left out on purpose: composing layers, effects and text (that is an editor) | PSD and PSB, every colour mode, depth and compression, groups, masks, further channels, metadata (part105, right on Velocity and the CPU 2026-12-24) |
| BCn | complete (part100) | every format (part100); BC1 to BC5 at etcpak's quality and at all of rgbcx's levels (part114, right on Velocity 2026-12-24); BC7 with all of bc7enc's settings (part115, right on Velocity and the CPU 2026-12-24) and with bc7e's eight modes (part116, right on Velocity 2026-12-24); rate-distortion with all of bc7enc_rdo's settings, for every format but BC6H (part117, not run yet); ETC2/ASTC later |

## Audio

| Codec | Decoder | Encoder |
|---|---|---|
| Opus | Every option of libopus 1.5.2 without its neural nets (deep PLC, DRED, OSCE; off unless it is built with them): in-band FEC (`decode_fec`), phase inversion off, reset and the projection decoder (family 3) pass on Velocity, CUDA and WebGPU (2026-12-24), Wasm and OpenCL to come | Every mode (CELT, SILK, hybrid, FEC, DTX), complexity 0 to 10 with the analysis, every packet as libopus's: pass on Velocity, CUDA and WebGPU (2026-12-24), Wasm and OpenCL to come (`PLAN-Opus-SILK-Encoder.md`). The multistream encoder (surround, ambisonics, matrix, any layout) the same. Files with more than two channels (Ogg, MP4, WebM): pass on Velocity |
| Vorbis | complete (floor type 0 of the encoders until 2001: part124, passes on the CPU (Velocity), other backends to come) | all of libvorbis 1.3.7 (`VorbisEncoderGpu`, 2026-12-23), byte for byte on Velocity and CUDA; other backends to come |
| FLAC | complete | every setting and metadata block of libFLAC 1.5.0, 4-32 bits (2026-12-24: Velocity and CPU, other backends to come); smaller than libFLAC's files at the same level, so not byte-identical |
| MP3 | complete: Layer III, and Layers I and II (part126, 2026-12-24: Velocity and CPU, other backends to come) | scfsi, preflag, all of MPEG-2's scalefactor partitions, a reservoir for VBR, the header's options and channel modes, an average bit rate, free format (part118, not run yet), mixed blocks, intensity stereo (part119, 120, not run yet) |
| Sound files | `AudioLoaderGpu` (Ogg, MP3, FLAC, WAV, Wave64, AIFF, AU, WebM, Matroska, MP4) is of 2026-12-23 and passes on the CPU (Velocity), other backends to come. ADPCM (IMA's, Microsoft's), CAF, AAC frames of ADTS files, FLAC in Ogg from before 1.1.1: written 2026-12-23, not run yet. G.722, G.726, Yamaha's ADPCM and GSM 06.10 (part123, 2026-12-24): pass on Velocity. Dialogic's (OKI), Creative's, the Xbox's and Duck's ADPCM (part 142, 2026-12-24): pass on Velocity. Missing: MACE; the ADPCM of single games' own files, later | `OggOpusEncoder`, `Mp3EncoderGpu`, `FlacEncoderGpu`, `OggVorbisEncoder` write whole files; WAV, Wave64, AIFF, AU and CAF by `SoundFileEncoderGpu` (part121: passes on Velocity), ADPCM in them (Microsoft's, IMA's with 4 and 3 bits, Apple's packets; part122). FLAC into Ogg, and Vorbis, FLAC and MP3 as the sound of WebM, Matroska and MP4 files: written 2026-12-23, not run yet |

## Compression

| Codec | Decompress | Compress |
|---|---|---|
| zlib/DEFLATE | complete: zlib, gzip with several members, raw, dictionaries (`DeflateDecoderGpu`, right on Velocity) | every setting of zlib 1.3.1, byte for byte (`DeflateEncoderGpu`, right on Velocity; levels 1 to 3 rebuilt in part112: 2493 of 2493 files) |
| LZ4 | complete, with dictionaries and blocks without a frame (right on Velocity) | complete: every level, block size and linked blocks (right on Velocity), dictionaries and blocks without a frame (part111, right on Velocity but for blocks larger than a wave: fixed in part113c, not run yet), as liblz4 1.10.0, byte for byte |
| GDeflate | complete | complete: levels 0 to 12 of Microsoft's reference, byte for byte (part113, right on Velocity), and codes without matches |
| Snappy, shuffle/bitshuffle | complete | complete |

## Order (most user-visible first)

1. ~~VP8 inter-frame decoder~~ DONE 2026-12-14 (`Vp8DecoderGpu`, 62 libvpx vectors, MD5 per frame).
2. ~~AV1 decoder~~ DONE (libaom's vectors, every tool).
3. ~~VP9 decoder profiles 1-3~~ DONE.
4. Video encoders: VP8 and VP9 have their tools (VP9's to be run in the browsers), AV1's are in work; of the rate control the crf is open (R5).
5. Opus SILK/hybrid encoder (done); Vorbis encoder (done); MP3 encoder features.
6. JPEG decode modes; PNG quantizing (written, part101); WebP lossy partitions + options (written, part106); BCn BC2/BC6H (done, part100); PSD (done, parts 104 and 105); compression levels.

Test coverage note: the VP8, VP9 and AV1 decoders run their references' conformance vectors. Every item above lands with the
reference's own vectors or a byte-exact oracle comparison, not a round trip through our own code.

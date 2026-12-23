# Video codecs

Namespaces `SpawnDev.Codecs.Video.Vp8`, `.Vp9`, `.Av1`. Patent-clean through the AOMedia patent pledge. Inter frames
are decoded by `Vp8DecoderGpu`, `Vp9DecoderGpu` and `Av1DecoderGpu` and encoded by `Vp9EncoderGpu` and, in
files, by `VideoFileEncoderGpu` (VP8, VP9, AV1); the other VP8 and AV1 classes handle key frames (intra frames) only. Planes are YUV, tightly packed unless a stride argument says otherwise
(8-bit 4:2:0 except where a decoder's format says more).

## VP8

| Class | What it does |
|-------|--------------|
| `Vp8KeyframeEncoderGpu` | Keyframes: prediction, forward DCT / WHT, quantization, reconstruction, bool-coded tokens and the frame header, all as kernels. One token partition. Any width and height (odd sizes pad on the device). |
| `Vp8DecoderGpu` | The VP8 stream decoder: key and inter frames, every libvpx feature (last / golden / alt-ref references with sign bias, golden / alt-ref refresh and copy, hidden frames, NEAREST / NEAR / ZERO / NEW / SPLIT motion vectors, six-tap, bilinear and full-pixel prediction for versions 0-3, inherited probabilities, persistent segment maps, loop-filter deltas). Every output frame of libvpx's 62 VP8 conformance vectors has libvpx's MD5. `DecodePacketAsync` (managed, `ArrayView1D` into a caller view, browser `TypedArray`) returns the picture as tight I420 or null for a hidden frame; `DecodeFileAsync` reads IVF or WebM (with a WebM alpha stream). |
| `Vp8FullKeyframeDecoderGpu` | Decodes the whole keyframe syntax libvpx / libwebp write: segmentation, per-segment quantizers and filter levels, all intra modes including B_PRED, multiple token partitions, the normal and simple loop filters. Identical planes to ffmpeg on 182 real files. Hostile input (truncated or corrupt partitions) throws `Vp8DecodeException` with the reason. |
| `Vp8KeyframeDecoderGpu` | The decoder matched to this library's own encoder (needs `baseQIndex`); use `Vp8FullKeyframeDecoderGpu` for files from elsewhere. |

```csharp
using var enc = new Vp8KeyframeEncoderGpu(accelerator);
byte[] frame = await enc.EncodeKeyFrameAsync(y, ySrcStride: width, u, uvSrcStride: width / 2, v, width, height, baseQIndex: 30);

using var dec = new Vp8FullKeyframeDecoderGpu(accelerator);
var picture = await dec.DecodeKeyFrameAsync(frame);   // picture.YPlane, UPlane, VPlane, Width, Height
```

On the device: `EncodeKeyFrameAsync(ArrayView1D y, ..., ArrayView1D output)` returns the length;
`DecodeKeyFrameAsync(ArrayView1D encoded, int length, ArrayView1D yOut, uOut, vOut)` writes caller-owned planes
(`GetLumaPlaneSize` / `GetChromaPlaneSize` size them). `ReadFrameTagAsync` reads the 10-byte header.

## VP9

| Class | What it does |
|-------|--------------|
| `Vp9EncoderGpu` | `new Vp9EncoderGpu(Accelerator accelerator)`; `EncodeFrameAsync(yPlane, uPlane, vPlane, width, height, output, baseQIndex = 30, forceKeyFrame = false)` (planes on the accelerator, returns `Vp9EncodedFrame(Length, IsKeyFrame)`) or the same with `ReadOnlyMemory<byte>` planes (returns the bytes and `IsKeyFrame`). A key frame, then frames predicted from the frame before, with a key frame every `KeyFrameInterval` frames (default 128). Motion search (`MotionSearch`, default on): three-level pyramid (+-38 pixels), half and quarter-pel refinement, merge with the neighbours' MVs. Inter frames quantize with a dead zone, adapt their probabilities backward and use the previous frame's motion vectors as candidates. Tiles are supported (internal `TileColumnsLog2` / `TileRowsLog2`, each tile its own bool coder; libvpx's tile boundaries); the default is one tile, since tiles cost this encoder bytes (inter frames +5 to 8%) and time and only help a multi-threaded decoder. Entropy coding in parallel on the GPUs (symbols per 16x16 leaf + a parallel bool coder; the serial walkers on the CPU accelerators, the same bytes): CUDA, RTX 4070, q40, 1920x1080 key frame 43 ms, inter frame 22 ms. Profile 0, 4:2:0, 8 bits, fixed quantizer. |
| `Vp9KeyframeEncoderGpu` | Keyframes: uncompressed and compressed headers, partition tree, 16x16 leaves with DC prediction, DCT, quantization, coefficient tokens, tiles (as `Vp9EncoderGpu`, one by default). Any size. |
| `Vp9DecoderGpu` | `new Vp9DecoderGpu(Accelerator accelerator)`; `DecodePacketAsync(packet)` and `DecodeFileAsync(byte[] file)` (WebM / Matroska first V_VP9 track, or IVF). Profiles 0..3 (4:2:0 / 4:2:2 / 4:4:0 / 4:4:4, 8, 10 and 12-bit; above 8 bits the pictures hold 16-bit little-endian samples, `Vp9PictureFormat.BitDepth`), every libvpx feature: inter frames, compound and scaled references, tiles, segmentation, lossless, hidden / show-existing frames, superframes, WebM alpha. Every frame of libvpx's 303 profile-0 conformance vectors decodes to libvpx v1.17.0's output bit for bit. The loop filter builds every superblock's masks in a separate parallel pass and takes the horizontal edges from a precomputed plan; 1080p, ms per frame: CUDA 4.27 -> 2.0, Velocity Vector128 735 -> ~325, Vector256 ~205 (`vp9-lf-bench` times it on any backend). |
| `Vp9KeyframeDecoderGpu` | Obsolete (marked `[Obsolete]`; use `Vp9DecoderGpu`, which also decodes `Vp9KeyframeEncoderGpu` output). Keyframes only; width and height must be multiples of 64. |

## AV1

| Class | What it does |
|-------|--------------|
| `Av1KeyframeEncoderGpu` | Keyframes only: temporal delimiter, sequence header and frame OBU (OBU framing and leb128 sizes written on the device), DC prediction, 16x16 blocks, forward transforms, quantization, the Daala range coder. Any picture size (edge superblocks coded with 8x8 leaves). 8-bit 4:2:0; no loop filter, CDEF or restoration. Tiles are coded in parallel, and the transforms of a tile in a wavefront: `TileSizeSuperblocks` (default 1 = one 64x64 superblock per tile, the fastest) and `MaxTiles` (default 256, what the hardware decoders measured take). The sequence header signals the AV1 level and tier the stream really conforms to (`Av1Level`, AV1 spec Annex A.3: picture size, frame rate from `SetFrameRate` (default 30), tile grid and the coded bytes decide; `seq_level_idx` 31 when it fits no level). `LevelLimit` keeps the tile grid inside a level: a slower encode, and a stream every decoder of that level must decode. Frames stored as one sequence take one sequence header: `Av1Isobmff.UnifySequenceHeaders`. libdav1d decodes the output. |
| `Av1DecoderGpu` | `new Av1DecoderGpu(Accelerator accelerator)`; `WarmUpAsync()`; `DecodeFileAsync(byte[] file)` (IVF, WebM / Matroska, MP4 plain or fragmented; one `Av1VideoFrame` per shown temporal unit); `DecodePacketAsync(ReadOnlyMemory<byte> temporalUnit)` returns `Av1VideoFrame?` (tight planar Y, U, V in `Planes`, aomdec `--rawvideo` layout: 16-bit little endian above 8 bits, grey chroma for monochrome); `DecodePacketAsync(packet, ArrayView1D<byte, Stride1D.Dense> dst)` writes the picture on the accelerator (no readback) and returns its `Av1PictureFormat`; in the browser `DecodePacketAsync(TypedArray)` returns an `Av1VideoFrameJS` (`Uint8Array`). The whole AV1 decoding process runs in kernels: every intra and inter tool (compound, scaled references, OBMC, warped motion, inter-intra, wedge / difference masks), intra block copy, palette, the loop filter, CDEF, loop restoration, superres and film grain; 8 and 10-bit, 4:2:0 / 4:2:2 / 4:4:4 / monochrome. Bit-exact with libaom v3.15.3: all 242 libaom conformance vectors (611 pictures) and SVT-AV1 MP4 files as ComfyUI's SaveVideo writes them (CRF 24 and lossless). One picture per temporal unit, as aomdec. `Av1Packets.ReadFile` reads the packets of a file. |
| `Av1KeyframeDecoderGpu` | Superseded by `Av1DecoderGpu`. `DecodeSingleTileAsync(byte[] tileBytes, int width, int height, int baseQIndex = 32)` for single-tile key frames (raw tile bytes, not an OBU stream). Width and height must be multiples of 64. Managed overload only so far. No inter-frame decode. |

## Files: encode, load, mux

| Class | What it does |
|-------|--------------|
| `VideoFileEncoderGpu` | `new VideoFileEncoderGpu(Accelerator accelerator)`; `EncodeAsync(frames, width, height, fpsNum, fpsDen, audio = null, options = null)` returns the file bytes. RGB frames (ComfyUI IMAGE layout, float32 H x W x 3) to YUV 4:2:0 to VP8, VP9 or AV1 on the accelerator; optional audio (interleaved float) to Opus; muxed to MP4, WebM or MKV. Overloads: `IReadOnlyList<float[]>`, frames already on the accelerator (`ArrayView1D<float, Stride1D.Dense>` holding N x H x W x 3, plus `frameCount`), and in the browser `IReadOnlyList<Float32Array>` (returns a `Uint8Array`). VP8 needs CUDA, OpenCL, WebGPU, Wasm or a CPU backend (not WebGL). |
| `VideoFileEncodeOptions` | `Container` (`Mp4` default, `WebM`, `Mkv`), `Codec` (`Vp9` default, `Av1`, `Vp8`), `QIndex` (1..255, VP8 0..127; null = 30 for VP8 and VP9, 32 for AV1; VP9 also 0: lossless, the decoded YUV 4:2:0 pictures are exactly those the RGB frames were converted to), `AudioBitrate`, `KeyFrameInterval` (null = 128, 1 = key frames only; AV1 also codes a key frame where an inter frame would be larger than the last key frame, at a scene cut for example), `Av1LevelLimit` (AV1: null = the fastest tile grid, which signals a high level or "maximum parameters" for most sizes; an `Av1Level` constant such as `Level5_1` = a grid inside that level; either way the file signals the level it conforms to), `Vp8TokenPartitions` (VP8: 1, 2, 4 or 8, for decoders that read them in parallel; null = by picture size), `Vp8Segments` (VP8: up to four segments with their own quantizer and loop filter level: a region of interest with one map for the clip or one for each frame, or `Vp8Segments.AdaptiveQuantization()`), `Vp8Filter` (VP8: `Vp8FilterOptions`: the simple loop filter, sharpness 0..7, level deltas by reference and by mode; the level itself is chosen for each frame), `Vp8QuantizerDeltas` (VP8: -15..15 added to `QIndex` for luma DC, the DC block's DC and AC, chroma DC and AC), `Vp8Version` (VP8: 0 six-tap prediction; 1..3 bilinear, 3 also with full-pixel chroma vectors: faster to decode, larger files), `Vp9Filter` (VP9: `Vp9FilterOptions`: sharpness 0..7, level deltas by reference and for the zero vector and others; the level itself is chosen for each frame), `Vp9QuantizerDeltas` (VP9: -15..15 added to `QIndex` for luma DC, chroma DC and chroma AC), `Vp9ErrorResilient` (VP9: a lost frame leaves those after it readable; larger files), `Vp9FrameParallel` (VP9: decoders can work on several frames at once; slightly larger files), and `QIndexFromCrf(crf)` (libvpx / libaom quantizer_to_qindex). One fixed quantizer for every frame, no rate control: the same crf does not give the file size libvpx / libaom give. |
| `VideoLoaderGpu` | `new VideoLoaderGpu(Accelerator accelerator)` (keep one per accelerator: it holds the kernels it built; `IDisposable`); `WarmUpAsync()` builds the kernels a load uses ahead of time, AV1 first, then Opus, then VP9; a load that comes meanwhile starts or joins the ones it needs; `WarmUpAsync(everyTool: true)` adds the AV1 parser for rare tools (screen recordings, for example), which is otherwise built by the first stream that needs it (later loads of 24 frames 512x384: 1 - 4 s); `LoadedVideo.Timings` (`LoadTimings`) splits a load into kernel builds, each frame, audio and demux; `LoadAsync(byte[] file)` returns `LoadedVideo`: the container (WebM / Matroska, MP4 plain or fragmented, IVF) and codec (VP9, AV1) sniffed from the bytes. Frames bit-exact with ComfyUI's LoadVideo -> GetVideoComponents: every float of ComfyUI's output for AV1 MP4s from SVT-AV1 (untagged: swscale's default BT.601) and ComfyUI's own SaveVideo files (BT.709, 8 and 10-bit, WebM and MP4); the matrix follows the stream's matrix_coefficients (1 BT.709; 2, 5, 6 BT.601; others, full range and non-4:2:0 throw until measured). Frame rate: Matroska DefaultDuration, MP4 frames over the track duration, IVF rate / scale. Audio: Opus (WebM or MP4: pre-skip trimmed); any other codec (ComfyUI's MP4s carry AAC) comes back undecoded in `LoadedVideo.UndecodedAudio` (codec, AudioSpecificConfig, rate, channels, timescale, PrimingSamples from the edit list, packets with presentation times) for SpawnDev.MultiMedia's decoder. `BitDepth` (8 / 10) and `TransferCharacteristics` (H.273 code from the AV1 sequence header: 13 sRGB on ComfyUI's files, 2 unspecified; for VP9, whose bitstream has none, the Matroska Colour element's) are what ComfyUI's GetVideoComponents turns into bit_depth and color_space. WebM with VP9 is `WebMVideoLoaderGpu`'s path. `Mp4Demuxer` (Container/Mp4) reads every track's samples with times. |
| `WebMVideoLoaderGpu` | `new WebMVideoLoaderGpu(Accelerator accelerator)`; `LoadAsync(byte[] file)` returns `LoadedVideo(Width, Height, FrameRate, Frames, Audio)`: a VP9 WebM to RGB frames bit-exact with ComfyUI's LoadVideo (all 108 frames of the three ComfyUI-written VP9 test files), the frame rate and the Opus audio (pre-skip and DiscardPadding trimmed). Only VP9 4:2:0 video loads; AV1 and VP8 video do not load yet (no inter-frame decoder for them), so ComfyUI's own SaveVideo (AV1) files do not load. |
| `Yuv420ToRgb16Gpu` | `ConvertToFloat(ArrayView<byte> planes, int width, int height, ArrayView<float> rgb)`: YUV 4:2:0 to RGB as ComfyUI's LoadVideo does (16-bit RGB, bilinear chroma, BT.601 limited). |
| `Mp4Writer` | `new Mp4Writer(Stream output, bool leaveOpen = false)`; `AddVideoTrack` (`Mp4Av1Track` or `Mp4Vp9Track`), `AddAudioTrack(Mp4OpusTrack)`, `WriteFrame(track, data, dts, duration, key)`, `Finish()`. ISO BMFF muxer for AV1 or VP9 video and Opus audio; byte-identical with `ffmpeg -c copy -fflags +bitexact` on 10 AV1 / Opus fixtures. Not covered: a track starting after 0 (throws), colr, files over 4 GiB (written but untested against ffmpeg). |
| `WebMWriter` | `new WebMWriter(Stream stream, WebMWriterOptions? options = null, bool leaveOpen = false)`; `AddVideoTrack`, `AddAudioTrack`, `WriteFrame(trackNumber, data, timestampMs, keyFrame, ...)`, `Finish()`. `WebMWriterOptions.DocType` is "webm" (default) or "matroska" (a valid .mkv with the same layout; not byte-identical with ffmpeg's matroska muxer). Written clean-room from RFC 8794, RFC 9559 and the WebM guidelines, with ffmpeg's output observed as a black box; its WebM files are byte-identical with `ffmpeg -c copy -fflags +bitexact` on 21 fixtures. |

## Batches of frames

The encoders take a batch of frames in one call (`EncodeKeyFramesBatchAsync`): the frames sit in consecutive slots of
one buffer and every kernel runs once per step with one thread (or one thread group) per frame. One upload and one
readback per batch instead of one per frame. The output of a batch is identical to encoding the frames one by one.

## Limits and open work

- No rate control: every encoder takes one fixed quantizer (`baseQIndex` / `QIndex`).
- Encoders: VP8 writes inter frames through `VideoFileEncoderGpu` (`Vp8KeyframeEncoderGpu` alone codes key frames). AV1 writes inter frames through `VideoFileEncoderGpu` (one reference, 16x16 blocks, quarter-pixel
  motion, DC intra blocks where the picture is new, the loop filter in key frames (`LoopFilter`) and inter frames, no CDEF yet; `Av1KeyframeEncoderGpu` alone codes key frames). VP9 key frames are DC
  prediction with 16x16 leaves only.
- VP9 encoder, not done yet (Plans/PLAN-VP9-Encoder-Inter-Frames.md): large skipped partitions (32x32 / 64x64),
  a loop filter on the reconstruction, intra blocks in inter frames,
  scene-cut key frames, high-precision MVs, golden / altref, tuning of the motion search's cost settings, and the
  browser's own VP9 decoder in the browser lanes. The Wasm and OpenCL lanes were not run for the inter-frame encoder.
  Lossless is not implemented. Pictures wider than `Vp9InterEntropy.MaxMiCols * 8` pixels throw `NotSupportedException`.
- Decoders: `Av1DecoderGpu` has no known limit inside AV1 Main and High profile (12-bit Professional streams have no
  conformance vectors here yet); `Av1KeyframeDecoderGpu` (superseded) decodes multiples of 64 pixels, key frames only; `Vp9DecoderGpu` decodes
  profiles 0..3 (libvpx's 11 profile 1..3 vectors bit-exact on CUDA; the other backends follow in the release gate) and is bit-exact with libvpx on the CPU accelerator, Velocity, CUDA,
  OpenCL and WebGPU (WebGL leaves the VP9 decoder tests out; on Wasm `Vp9Decode_EveryFrame` exceeds its 1 h test limit),
  and its performance work continues (Plans/PLAN-VP9-Decoder-GPU-Speed.md).
- Loading: `VideoLoaderGpu` loads VP9 / AV1 (8 and 10-bit 4:2:0, BT.601 / BT.709 studio range); full range, other matrices and chroma layouts throw. Its audio differs from ComfyUI's
  by max |diff| 3.3e-4 (about -70 dB) in the CHANGELOG measurement.
- In the browser (WebGPU), the full WebGPU test lane with the VP9 decoder tests passes (1344 passed, 0 failed on 2026-11-16 with
  SpawnDev.ILGPU 5.4.34; on 11-11 it took 50 min and Chrome's GPU process peaked at 2.27 GB); WebGL still leaves the VP9 decoder tests out. On WebGPU the AV1 batch encode
  also differs from the single-frame encode; see [status.md](status.md).
- The GPU paths are checked bit for bit against CPU references: `Vp8KeyframeEncoder`, `Vp9KeyframeEncoder`, the
  walkers and `Av1Decoder` in `SpawnDev.Codecs.References`, and `Av1KeyframeEncoder` (still in the main library; moving
  it to References is open work).

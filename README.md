<div align="center">

# SpawnDev.Codecs

**Image, video and audio codecs in C#, running on any GPU, in the browser or on the desktop.**

Every encoder and decoder is a chain of C# kernels that [SpawnDev.ILGPU](https://github.com/LostBeard/SpawnDev.ILGPU) compiles to WGSL, GLSL, WebAssembly, PTX, OpenCL C or SIMD CPU code.
No native binaries. No server. Patent-clean formats only.

[![NuGet](https://img.shields.io/nuget/v/SpawnDev.Codecs.svg?label=nuget&logo=nuget)](https://www.nuget.org/packages/SpawnDev.Codecs)
[![Downloads](https://img.shields.io/nuget/dt/SpawnDev.Codecs.svg?label=downloads)](https://www.nuget.org/packages/SpawnDev.Codecs)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE.txt)
[![.NET 10](https://img.shields.io/badge/.NET-10-512bd4.svg)](https://dotnet.microsoft.com/)
[![Sponsor](https://img.shields.io/badge/sponsor-LostBeard-ea4aaa.svg?logo=githubsponsors)](https://github.com/sponsors/LostBeard)

[Docs](Docs/README.md) | [What is verified](Docs/status.md) | [Changelog](CHANGELOG.md) | [Plans](Plans/)

</div>

---

## What it is

SpawnDev.Codecs is a codec library for .NET where the codec work itself, from colour conversion to the entropy coder,
runs on the accelerator you hand it. The host is a pure coordinator: it uploads the input, launches kernels in order
and reads back the finished file or picture. The same library and the same kernels run:

- **in the browser** (Blazor WebAssembly) on WebGPU, WebGL or WebAssembly, with nothing leaving the user's machine, and
- **on the desktop** (Windows, Linux, macOS) on CUDA, OpenCL or the CPU.

## Highlights

- **Image codecs, checked against the reference libraries.** PNG (still and animated, Adam7, 16-bit,
  text chunks), JPEG (baseline and progressive), WebP (lossless, lossy, alpha, animation), GIF and BMP, encode and
  decode, layered PSD and PSB, plus one `ImageDecoderGpu` that recognizes the format. All BCn texture blocks (BC1 to BC7, BC6H included) and the byte compressors
  (zlib / gzip / deflate, LZ4, Snappy, GDeflate, shuffle filters) run on the accelerator too.
- **Byte-identical with the reference encoders where the format allows it:** WebP lossy encode matches libwebp 1.6.0
  for every method 0-6 (stills and animations; with libwebp's own alpha coding, `WebPAlphaEncodeOptions.Method`, files
  with transparency are byte-identical too: 145 transparent test pictures, and SpawnGen's animations equal ComfyUI's
  files), WebP lossless encode with `WebPEncodeOptions.Method` matches libwebp 1.6.0 (`cwebp -lossless`) for every
  method 0-6, quality, `-exact` and `-near_lossless` (1,039 files; ALPH payloads with every alpha option: 1,016), and
  JPEG encode matches libjpeg-turbo file for file; WebP and JPEG decode match libwebp and libjpeg-turbo pixel for pixel.
- **Video:** VP8, VP9 and AV1 encoders and decoders. The VP9 encoder writes inter frames (motion search, parallel entropy
  coding, tiles) and the VP9 decoder decodes every profile (0..3: 4:2:0 / 4:2:2 / 4:4:0 / 4:4:4, 8 / 10 / 12-bit) and
  matches libvpx bit for bit on its 303 profile-0 and 11 profile 1..3 conformance vectors; the VP8 decoder (`Vp8DecoderGpu`, key and inter frames) matches libvpx bit for bit on its 62 VP8 conformance
  vectors; the AV1 decoder (`Av1DecoderGpu`, every AV1 tool, 8 / 10-bit, IVF / WebM / MP4) matches libaom bit for bit on
  its 242 conformance vectors; the AV1 and VP8 encoders write inter frames in files. `VideoFileEncoderGpu` turns frames and audio into an MP4, WebM or MKV file in one call and
  `VideoLoaderGpu` loads VP8, VP9 and AV1 from WebM, Matroska, MP4 and IVF back as RGB frames, bit-exact with ComfyUI's
  LoadVideo, in every chroma format, bit depth and colour matrix, with Opus, Vorbis, MP3, FLAC or PCM sound.
- **Audio:** an Opus decoder and an Opus encoder (SILK, CELT, hybrid, in-band FEC, DTX, automatic choice of the coder) that are
  byte-identical with libopus 1.5.2 on every packet of real streams, Vorbis decoders that match libvorbis, a FLAC encoder and decoder,
  and an MP3 encoder and decoder. `AudioLoaderGpu` turns a sound file (Ogg, MP3, MP2, FLAC, WAV, AIFF, AU, CAF, WebM, MP4, also with ADPCM, G.722, G.726 and GSM) into samples, and `SoundFileEncoderGpu` writes WAV, Wave64, AIFF, AU and CAF, with ADPCM too.
- **One API shape everywhere.** Every entry point has three overloads: data already on the accelerator (`ArrayView1D`),
  a JS typed array in the browser (`TypedArray`, never touching the .NET heap) and managed memory (`byte[]`).
- **Bounded launches.** Serial stages (bit writers, entropy coders) are resumable chains of short launches, so no kernel
  holds the GPU long enough to stall the desktop or trip the OS watchdog.
- **Fast first use in the browser.** The PNG and WebP encoders' heaviest WebGPU kernels ship precompiled inside the DLL
  (SpawnDev.ILGPU's embedded precompiled shaders; nothing to configure), so a cold first save skips most shader
  generation: SpawnGen's WebP warm-up in Chrome on an RTX 2060 PC went from 43.7 s to 27.1 s. Every codec's
  `WarmUpAsync` prepares the rest while a page is idle (`WebPLossyEncoderGpu.WarmUpAsync(options)` also prepares
  libwebp's alpha coding and the first dispatches of the options you will encode with).

## Status

The 1.1.15 release gate (2026-12-12, SpawnDev.ILGPU 5.4.74) ran every class on every lane: CUDA, OpenCL and Velocity
1280 / 0 each, the CPU accelerator 3456 / 0, and in Chrome WebGPU 1273 / 0, Wasm 1273 / 0 and WebGL 410 / 0. The 1.1.9 and
1.1.11 gates also ran on an RTX 2060 PC. WebGL has no scatter stores, so the serial frame coders (the video frame coders, the Opus coders)
are not offered there; their building blocks are. [**Docs/status.md**](Docs/status.md) lists every codec by backend
with the evidence and the open items; where it disagrees with this page, that file wins.

## Install

```bash
dotnet add package SpawnDev.Codecs
```

Requires **.NET 10**. Depends on [SpawnDev.ILGPU](https://github.com/LostBeard/SpawnDev.ILGPU) 5.4.74 (which brings
[SpawnDev.SpawnJS](https://github.com/LostBeard/SpawnDev.SpawnJS)) and [SpawnDev.EBML](https://github.com/LostBeard/SpawnDev.EBML).
The CPU reference implementations (for verification, with Concentus for Opus) are a separate project,
`SpawnDev.Codecs.References`, so the main library has no third-party codec dependency.

## Quick start

### 1. Create an accelerator

The application owns the accelerator; codec classes never dispose it.

```csharp
// Desktop: CUDA when present, then OpenCL, then CPU
using ILGPU;
using SpawnDev.ILGPU;

using var context = Context.Create(b => b.CPU().Cuda().OpenCL());
using var accelerator = context.CreatePreferredAccelerator(new AcceleratorRequirements { RequiresAtomics = true });
```

```csharp
// Blazor WebAssembly: WebGPU, falling back to WebGL, then Wasm
using SpawnDev.ILGPU;

var builder = Context.Create();
await builder.AllAcceleratorsAsync();
var context = builder.ToContext();
var accelerator = await context.CreatePreferredAcceleratorAsync();
```

### 2. Decode any image

```csharp
using SpawnDev.Codecs.Images;

using var images = new ImageDecoderGpu(accelerator);
DecodedImage picture = await images.DecodeAsync(File.ReadAllBytes("photo.jpg"));
// picture.Info: Format, Width, Height, HasAlpha, BitDepth, FrameCount, Orientation
// picture.Pixels: Width x Height x 4 bytes of RGBA8
```

### 3. Encode WebP, PNG, JPEG

```csharp
using SpawnDev.Codecs.Images.Png;
using SpawnDev.Codecs.Images.Jpeg;
using SpawnDev.Codecs.Images.WebP.Lossy;

using var webp = new WebPLossyEncoderGpu(accelerator);
byte[] lossy = await webp.EncodeAsync(rgba, width, height, new WebPLossyEncodeOptions { Quality = 80 });   // alpha -> VP8X + ALPH

using var png = new PngEncoderGpu(accelerator);
byte[] lossless = await png.EncodeAsync(rgba, width, height, new PngEncodeOptions
{
    TextChunks = new Dictionary<string, string> { ["parameters"] = "seed 1, 20 steps" },
});

using var jpeg = new JpegEncoderGpu(accelerator);
byte[] photo = await jpeg.EncodeAsync(rgba, width, height, new JpegEncodeOptions { Quality = 90, Progressive = true });
```

### 4. Keep it on the device

When the pixels are already in a GPU buffer (a render target, a model's output), use the `ArrayView1D` overload: the
encoder reads them where they are and writes the file into a buffer you own. Only a few integers cross to the host.

```csharp
long capacity = PngEncoderGpu.GetMaxEncodedSize(width, height);
using var file = accelerator.Allocate1D<byte>(capacity);
int length = await png.EncodeAsync(rgbaOnDevice.View, width, height, file.View);
```

In the browser the `TypedArray` overloads take and return JS typed arrays (`Uint8Array`, `Float32Array`), so a picture
from `fetch`, OPFS or a canvas goes to the GPU and back without entering the .NET heap. See [Docs/api.md](Docs/api.md).

### 5. Video and audio

```csharp
using SpawnDev.Codecs.Video.Vp8;
using SpawnDev.Codecs.Audio.Opus;
using SpawnDev.Codecs.Audio.Vorbis;

using var vp8 = new Vp8KeyframeEncoderGpu(accelerator);
byte[] frame = await vp8.EncodeKeyFrameAsync(y, width, u, width / 2, v, width, height, baseQIndex: 30);

using var vp8Decoder = new Vp8FullKeyframeDecoderGpu(accelerator);
var decoded = await vp8Decoder.DecodeKeyFrameAsync(frame);   // YPlane, UPlane, VPlane

using var vorbis = new VorbisAudioDecoderGpu(accelerator, identificationHeader, setupHeader);
float[] pcm = await vorbis.DecodePacketAsync(packet);        // interleaved samples of one packet

using var opusEncoder = new OpusEncoderGpu(accelerator, 48000, 2, OpusEncoderApplication.Audio) { Bitrate = 96000 };
byte[] opusPacket = await opusEncoder.EncodePacketAsync(pcm16, frameSize: 960);   // 20 ms of interleaved int16

using var opusDecoder = new OpusDecoderGpu(accelerator, 48000, 2);
float[] opusPcm = await opusDecoder.DecodePacketAsync(opusPacket);
```

## What is in the box

| Area | Encode | Decode |
|------|--------|--------|
| **PNG** | `PngEncoderGpu`: deflate on the accelerator (independent blocks), adaptive filters, every colour type and depth (palettes, 1 to 16 bits), Adam7, tEXt / iTXt, ICC, EXIF, XMP, animations (APNG) | `PngDecoderGpu`: all colour types and depths, Adam7, tRNS, CRC and Adler-32 checks, animations (every frame, or the default image), text and metadata |
| **JPEG** | `JpegEncoderGpu`: baseline and progressive, 4:4:4 / 4:2:2 / 4:2:0, optimized Huffman tables, restart markers, EXIF orientation; byte-identical with libjpeg-turbo. The same, on Velocity so far: arithmetic coding, 12 bits, lossless (2 to 16 bits), every subsampling, RGB / CMYK / YCCK, scan scripts, own quantization tables, smoothing, metadata | `JpegDecoderGpu`: baseline, extended, progressive and lossless, Huffman or arithmetic coding, 8 and 12 bits (lossless 2 to 16), grey / YCbCr (all common subsamplings) / RGB / CMYK / YCCK, restart markers, EXIF orientation; bit-exact with libjpeg-turbo (arithmetic coding, 12 bits and lossless: on CPU and Velocity so far). Files without restart markers on many threads (on CPU and Velocity so far) |
| **WebP** | `WebPLosslessEncoderGpu` (VP8L, alpha planes, metadata, animation); `WebPLossyEncoderGpu` (VP8, byte-identical with libwebp, alpha via ALPH, ICC / EXIF / XMP, animation the WebPAnimEncoder way) | `WebPDecoderGpu`: lossless, lossy, ALPH, animations (lossy, lossless and mixed), ICC / EXIF / XMP |
| **GIF** | `GifEncoderGpu`: quantization, LZW, animations | `GifDecoderGpu`: LZW, interlace, transparency, disposal, animations |
| **BMP** | `BmpEncoderGpu` | `BmpDecoderGpu` |
| **PSD, PSB** | `PsdEncoderGpu`: all colour modes, 1 to 32 bits, every compression; layers (position, opacity, blend modes, Unicode names), groups, masks, saved selections and spot colours, merged picture with or without alpha, ICC / EXIF / XMP | `PsdDecoderGpu`: merged picture, every layer and every channel (masks, selections, spot colours); 1 to 32 bits, all colour modes and compressions; groups, blend modes, masks, ICC / EXIF / XMP |
| **AVIF** | `AvifEncoderGpu`: stills and animations, 4:2:0, 4:2:2, 4:4:4 or grey with 8, 10 or 12 bits, lossless (16 bits too), grids, layers, gain maps, alpha, orientation, colour description, ICC / EXIF / XMP | `AvifDecoderGpu`: 4:0:0 to 4:4:4, 8 to 12 bits, alpha, grids, layers, image sequences, clean aperture, rotation and mirroring, gain maps, 16 bits (sample transforms), ICC / EXIF / XMP |
| **Any image** | n/a | `ImageDecoderGpu` recognizes PNG, JPEG, WebP, AVIF, GIF, BMP and PSD on the device and dispatches |
| **VP8** | video files (`VideoFileEncoderGpu`: key and inter frames, golden and hidden frames, segments, bitrates in one or two passes); `Vp8KeyframeEncoderGpu` (single key frames, batches) | `Vp8DecoderGpu` (key and inter frames, bit-exact with libvpx on its 62 conformance vectors); `Vp8FullKeyframeDecoderGpu` (one key frame) |
| **VP9** | video files (`VideoFileEncoderGpu`: 8 to 12 bits, every chroma layout, lossless, bitrates in one or two passes); `Vp9EncoderGpu` (key frames, then inter frames with motion search; parallel entropy coding) and `Vp9KeyframeEncoderGpu` (keyframes, batches) | `Vp9DecoderGpu` (profiles 0..3, every libvpx feature, WebM alpha); `Vp9KeyframeDecoderGpu` is obsolete |
| **AV1** | video files (`VideoFileEncoderGpu`: 8 to 12 bits, 4:2:0 to 4:4:4 or grey, HDR colours, lossless, film grain, hidden frames, bitrates in one or two passes; every intra mode, transform type and filter of AV1); `Av1KeyframeEncoderGpu` (single key frames with DC prediction, batches) | `Av1DecoderGpu` (every AV1 tool: intra, inter with compound / scaled / OBMC / warped / inter-intra, intra block copy, palette, all loop filters, superres, film grain; 8 and 10-bit; IVF, WebM and MP4; bit-exact with libaom on its 242 conformance vectors); `Av1KeyframeDecoderGpu` is obsolete |
| **Vorbis** | `OggVorbisEncoder` (a whole `.ogg` file), `VorbisEncoderGpu` (packets): all of libvorbis 1.3.7, quality -1 to 10 or a held bitrate, 8 .. 200 kHz, 1 to 255 channels; byte-identical with it | `VorbisAudioDecoderGpu` (any channel count, block switching, libvorbis parity) |
| **FLAC** | `FlacEncoderGpu` (levels 0..8: fixed and LPC prediction, Rice coding, stereo decorrelation, MD5; any rate, 1..8 channels, 4..32 bits; every setting and metadata block of libFLAC) | `FlacDecoderGpu` (any conforming stream, 4..32 bits, MD5 check) |
| **MP3** | `Mp3EncoderGpu` (MPEG-1 / 2 / 2.5 Layer III, CBR or VBR, short blocks, bit reservoir, mid / side, Info frame; written from ISO 11172-3 / 13818-3) | `Mp3DecoderGpu` (MPEG-1 / 2 / 2.5 Layer III, MPEG-1 / 2 Layers II and I, free format, intensity and mid / side stereo, gapless; bit-exact with minimp3) |
| **Opus** | `OpusEncoderGpu` (SILK, CELT and hybrid, chosen as libopus does: 2.5 .. 120 ms, CBR / VBR / constrained VBR, complexity 0..10 with the speech and music analysis, in-band FEC, DTX, 8 .. 48 kHz; byte-identical with libopus 1.5.2), `OpusMultistreamEncoderGpu` (surround sound, ambisonics, up to 255 channels); `OggOpusEncoder` (a whole `.opus` file, also with surround sound) | `OpusDecoderGpu` (SILK, CELT, hybrid, mode switches, redundancy, loss concealment, in-band FEC, DTX; equal to libopus 1.5.2), `OpusMultistreamDecoderGpu` (surround sound and up to 255 channels) |
| **Textures** | `BcnEncoderGpu` (BC1 to BC7, BC6H from RGBA16F), `BcnRateDistortionGpu` (blocks that compress better) | `BcnDecoderGpu` (BC1 to BC7, BC6H to RGBA16F) |
| **Compression** | `DeflateEncoderGpu` (zlib's own files, every level), `ZlibCompressorGpu`, `DeflateGpu`, `Lz4FrameCompressorGpu`, `SnappyCompressorGpu`, `GDeflateCompressorGpu`; `ShuffleFilterGpu` and `WeightPackGpu` (lossless tensor packing) | `DeflateDecoderGpu`, `InflateGpu`, `Lz4FrameDecompressorGpu`, `SnappyDecompressorGpu`, `GDeflateDecompressorGpu` |
| **Files** | `VideoFileEncoderGpu` (RGB frames + optional audio to MP4, WebM or MKV with VP8, VP9 or AV1 video and Opus, Vorbis, FLAC or MP3 audio) | `VideoLoaderGpu` (VP8 / VP9 / AV1 in WebM, Matroska, MP4 or IVF to RGB frames, frame rate and Opus, Vorbis, MP3, FLAC or PCM audio; AAC handed over undecoded), `WebMVideoLoaderGpu` (one WebM or Matroska file), `AudioLoaderGpu` (Ogg, MP3, FLAC, WAV, Wave64, AIFF, AU and the sound of WebM, Matroska and MP4) |
| **Containers** | Ogg (`OggOpusWriter`, `OggVorbisWriter`, `FlacEncoderGpu.EncodeOggAsync`), IVF, `WebMWriter` (WebM and MKV), `Mp4Writer` (AV1 or VP9 video, Opus, FLAC or MP3 audio) | Ogg, IVF, Matroska / WebM, an MP4 box reader |

RIFF / WAVE and AIFF readers and writers are in `SpawnDev.Codecs.References`. Video files (`VideoFileEncoderGpu`) and the decoders
have inter frames with VP8, VP9 and AV1. Limits that remain are listed per codec in [Docs/video.md](Docs/video.md) and [Docs/status.md](Docs/status.md).

## Backends

| Backend | Runs on | Kernels compile to | Where |
|---------|---------|--------------------|-------|
| **WebGPU** | GPU | WGSL | Browser |
| **WebGL** | GPU | GLSL ES 3.0 (no atomics or scatter stores: some codecs skip it) | Browser |
| **Wasm** | Web Workers | WebAssembly | Browser |
| **CUDA** | NVIDIA GPU | PTX | Desktop |
| **OpenCL** | Any OpenCL GPU | OpenCL C | Desktop |
| **CPU** | CPU cores | .NET (Velocity SIMD by default on 64-bit) | Desktop |

## How it works

```
  input (pixels, PCM, a file)        caller's ArrayView1D | TypedArray | byte[]
        |  one upload (or none: already on the device)
        v
  parallel stages     colour conversion, prediction, transforms, quantization, loop filters, filters
        |             (one thread per pixel / block / candidate)
        v
  serial stages       bit writers, range / bool / Huffman coders, the libwebp RD loop
        |             (one thread per stream, resumable: many short launches, state in device buffers)
        v
  container           RIFF / PNG chunks / JFIF / OBUs written by a kernel, one thread per output byte
        |
        v
  output              into the caller's view, or one readback into a byte[] / Uint8Array
```

The host never touches codec data: no per-pixel loops, no bitstream assembly, no entropy coding on the CPU. Stages that
look inherently sequential run on the GPU as single threads, split into bounded launches; the throughput work happens
inside the kernels. [Docs/architecture.md](Docs/architecture.md) has the rules and the reasons.

## Verification

Correctness is checked against the reference implementations, never against this library's own output:

| Codec | Oracle | Bar |
|-------|--------|-----|
| WebP lossy encode | libwebp 1.6.0 (through Pillow) | byte-identical files (methods 0-6; with transparency when `Alpha.Method` selects libwebp's alpha coding) |
| WebP lossy / lossless decode | libwebp | identical pixels |
| AVIF decode | dav1d's planes, converted by ITU-T H.273 in double precision | the nearest value (up to 1 in 500 samples 1 off); libavif opens the same files and is within its own rounding |
| WebP lossless encode with `Method` (and ALPH with `Method` / `AlphaQuality`) | libwebp 1.6.0 (cwebp) | byte-identical files (1,039) and ALPH payloads (1,016) |
| WebP lossless encode (default coder), PNG, GIF, BMP encode | libwebp / Pillow and our decoders | exact round trip; Pillow decodes our files to the same pixels |
| JPEG encode / decode | libjpeg-turbo (through Pillow) | byte-identical files / identical pixels |
| VP8 decode (key + inter frames) | libvpx | every output frame's MD5 on its 62 VP8 conformance vectors |
| VP8 keyframe decode | ffmpeg | identical planes on 182 files |
| VP9 decode | libvpx v1.17.0 (built from source) | bit-exact on every frame of 303 conformance vectors and 6 ComfyUI files |
| Vorbis decode | libvorbis (through libsndfile) | within 1e-4 per sample (observed 7.5e-7) |
| Opus decode | libopus 1.5.2 (fixed point, built from source) | equal PCM and final range on every packet of 21 streams |
| Opus encode | libopus 1.5.2 (fixed point, built from source) | byte-identical packets and equal final range on more than 250 streams: every coder, change between them, complexity, duration, rate mode and layout |
| MP3, MP2 and MP1 decode | minimp3 | bit-exact on 49 fixtures and ISO's conformance streams of Layers I and II |
| FLAC encode / decode | libFLAC, ffmpeg | our files decode to the source samples in libFLAC and in our decoder; the decoder reads 30 fixtures exactly |
| MP4 / WebM muxing | `ffmpeg -c copy -fflags +bitexact` | byte-identical files on 10 MP4 and 21 WebM fixtures |

Fixtures are made by scripts in [`scripts/`](scripts/) (the truth comes from the reference library), and every guard is
red-checked: the fix is disabled and the test must fail by name.

## Repository layout

| Path | Contents |
|------|----------|
| `SpawnDev.Codecs/` | The library |
| `SpawnDev.Codecs.References/` | CPU reference codecs (verification), Concentus for the CPU Opus reference |
| `SpawnDev.Codecs.Demo/` | Blazor WebAssembly demo and browser test host |
| `SpawnDev.Codecs.Demo.Shared/` | The shared test suite (`CodecsTestBase`) and its fixtures (`TestData/`) |
| `SpawnDev.Codecs.DemoConsole/` | Desktop host for the shared test suite |
| `SpawnDev.Codecs.Tests/` | xUnit tests |
| `PlaywrightMultiTest/` | The test runner (desktop and browser, every backend) |
| `scripts/` | Fixture generators (reference libraries), dev scripts |
| `Plans/` | Design documents and open work |
| `Docs/` | Topic documentation |

## Documentation

| | |
|---|---|
| [Status](Docs/status.md) | Every codec by backend, with the evidence |
| [Images](Docs/images.md) | PNG, JPEG, WebP, GIF, BMP, layered PSD: API, options, limits |
| [Video](Docs/video.md) | VP8, VP9, AV1: API, batches, limits |
| [Audio](Docs/audio.md) | sound files, Vorbis, FLAC, Opus, MP3, audio containers |
| [API shape](Docs/api.md) | The three overloads, buffers, zero copy in the browser |
| [Architecture](Docs/architecture.md) | Host as coordinator, bounded launches, browser shader budget |
| [Testing](Docs/testing.md) | PlaywrightMultiTest, fixtures and oracles, environment switches |
| [Changelog](CHANGELOG.md) | Every change, in detail |

## Build and test

```bash
dotnet build SpawnDev.Codecs.slnx
```

Tests run through **PlaywrightMultiTest**, which drives the desktop backends and a real Chromium for the browser
backends:

```bash
dotnet test PlaywrightMultiTest --filter "FullyQualifiedName~WebGPUCodecsTests.WebPLossy"
```

Details, environment switches and the per-test desktop script are in [Docs/testing.md](Docs/testing.md).

## Patent policy

Only formats with no patent exposure: PNG, JPEG (the patents on its arithmetic coding have expired), WebP, GIF, BMP, VP8 / VP9 / AV1 (AOMedia
patent pledge), Opus (RFC 6716), FLAC, Vorbis and MP3 (its patents expired in 2017). H.264, H.265 / HEIC and AAC are out of scope; for those, use platform
encoders through [SpawnDev.MultiMedia](https://github.com/LostBeard/SpawnDev.MultiMedia).

## Contributing

Issues and pull requests are welcome. A bug in this library, in SpawnDev.ILGPU or in SpawnDev.SpawnJS is fixed in that
library, not worked around in a consumer, so a good report is a failing test or a file that decodes wrong, with the
backend named. Run the tests for the lanes you touched before opening a pull request.

## Support the project

SpawnDev libraries are built and maintained by the SpawnDev development team, which uses AI agents in its daily work.
Everything is MIT-licensed and public, usable and forkable by anyone. If it is useful to you, stars, issues and sharing
what you build with it help.

## Credits

- [**ILGPU**](https://github.com/m4rs-mt/ILGPU) by Marcel Koester and contributors, the compiler that makes C# GPU kernels possible.
- [**SpawnDev.ILGPU**](https://github.com/LostBeard/SpawnDev.ILGPU), which adds the WebGPU, WebGL and Wasm backends and the Velocity CPU backend.
- [**SpawnDev.SpawnJS**](https://github.com/LostBeard/SpawnDev.SpawnJS), typed C# access to the browser's APIs.
- **Ported from** (permissive licences, attribution in [NOTICE.md](NOTICE.md)): libwebp, libvpx (the VP9 decoder), libaom
  (the AV1 decoder), libjpeg-turbo (JPEG's arithmetic coding), libopus and Concentus, minimp3 and PDMP3 (MP3 tables), etcpak and
  bc7enc and rgbcx (BCn), DirectXTex (the tables of BC6H).
- **Checked against** (run as black-box oracles): libjpeg-turbo, libwebp, libvpx, libaom / dav1d,
  libvorbis, libopus, libFLAC, ffmpeg and Pillow. The code that had been ported from FFmpeg (LGPL) was removed on
  2026-11-08; the Ogg Opus writer and encoder, the WebM writer and the FLAC encoder were rewritten clean-room from the
  specifications, and the MP3 encoder is written from ISO 11172-3 / 13818-3 with no LAME code.

Created by Todd Tanner ([@LostBeard](https://github.com/LostBeard)) together with a crew of Claude AI agents: Riker,
Data, Tuvok and Geordi. Live long and prosper. 🖖

## License

[MIT](LICENSE.txt). Upstream attribution for ported reference code is in [NOTICE.md](NOTICE.md).

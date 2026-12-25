# Image codecs

Namespace `SpawnDev.Codecs.Images` (and `.Png`, `.Jpeg`, `.WebP`, `.WebP.Lossy`, `.Avif`, `.Gif`, `.Bmp`, `.Psd`). Every class takes the
`Accelerator` in its constructor, compiles nothing there, loads its kernels once on its first async call (or in
`WarmUpAsync`, which every image codec has) and is reused across calls (one call at a time per instance). Every entry point has the three overloads described in [api.md](api.md); the examples below use the managed
one for brevity.

Pixels are tightly packed **RGBA8** (straight alpha, rows top to bottom) unless `PixelFormat.Rgba16` is requested
(16-bit samples, for example from a 16-bit PNG).

## Decode any format: `ImageDecoderGpu`

```csharp
using var images = new ImageDecoderGpu(accelerator);
ImageInfo info = await images.ReadInfoAsync(fileBytes);         // format, size, alpha, depth, frames, orientation
DecodedImage picture = await images.DecodeAsync(fileBytes);      // picture.Pixels = RGBA8
```

The format is recognized on the device from the file's signature (PNG, JPEG, WebP, AVIF, GIF, BMP, PSD) and the call goes to the
matching decoder (`images.Png`, `images.Jpeg`, `images.WebP`, `images.Avif`, `images.Gif`, `images.Bmp`, `images.Psd` expose them for
format-specific calls). Unrecognized bytes throw `ImageDecodeException`.

Animated files (GIF, PNG, WebP, AVIF) have the same functions here and on their own decoders:

```csharp
ImageFrameInfo[] frames = await images.ReadFramesAsync(fileBytes);   // rectangle, duration, disposal, blending of each
int plays = await images.ReadPlayCountAsync(fileBytes);              // 0 = without end
await images.DecodeFramesAsync(fileBytes, async (frame, picture) =>
{
    // picture.Pixels = the full canvas while this frame is displayed for frame.DurationMs
}, want: k => k % 2 == 0);                                           // optional: which frames
DecodedImage tenth = await images.DecodeFrameAsync(fileBytes, 9);    // one frame alone
```

`DecodeFramesAsync` goes through the animation once; the overload for accelerator memory leaves each canvas there. Any other file is an animation of one frame.

### Files from strangers: `DecodeLimits`

A file of a few hundred bytes can stand for a picture of many gigabytes. Every decoder has a property `Limits`; by default a picture (and each frame, tile and canvas) may have 268,435,456 pixels,
which is 16384 x 16384. A larger one is a `DecodeLimitException` before memory is taken for it: the file is not damaged, and it is no `ImageDecodeException`. `ReadInfoAsync` still reads its size.

```csharp
images.Limits = new DecodeLimits { MaxPixels = 50_000_000 };   // for every format; images.Png.Limits and the others can be set alone
images.Limits = DecodeLimits.None;                             // whatever the formats allow
```

`MaxOutputBytes` bounds what one call gives of an archive (2 GB by default), a sound (8 GB) or all frames of a film together (no bound by default). Files that claim more than their own data can
hold are refused as damaged in any case.

## PNG

`PngDecoderGpu` decodes every colour type and bit depth (1 to 16 bits, palette, grey, grey + alpha, RGB, RGBA), tRNS,
Adam7 interlacing, and checks critical-chunk CRCs and the zlib Adler-32. Inflate runs on the accelerator
(`InflateGpu`). `ReadTextAsync` returns the tEXt / iTXt (and zTXt) chunks, `ReadMetadataAsync` the ICC profile, EXIF, XMP and pixel density, `ReadChunksAsync` any
chunk by its type. Samples are given as stored: gamma and colour profiles are not applied.

Animated PNG (APNG): `DecodeAsync` gives the default image, which every program shows, and `ImageInfo.FrameCount` the number of frames. `ReadFramesAsync` lists
them (rectangle, duration, disposal, blending), `ReadLoopCountAsync` says how often they play (0 = forever, -1 = not an animation), `DecodeFrameAsync(k)` gives
the canvas while frame k is displayed, and `DecodeFramesAsync` every canvas in one pass, or those a predicate wants. All in 8 or 16 bits. Frames are drawn by the
formula of the PNG specification, rounded to the nearest value. `WarmUpAnimationAsync` also loads the kernels that only animations need.

`PngEncoderGpu` compresses with `ZlibCompressorGpu`: the image is cut into independent deflate blocks that compress in
parallel, each block ends on a byte boundary, and every block gets its own IDAT chunk (so a decoder can start before the
end). Options:

| `PngEncodeOptions` | Default | |
|---|---|---|
| `CompressionLevel` | 2 | effort of the match finder, 0 (stored) to 3; 4 = Huffman codes only |
| `ColorMode` | `Auto` | `Rgba`, `Rgb`, `Gray`, `GrayAlpha` (`Auto` picks the smallest exact one of these), `Palette` (up to 256 colours, alpha included), `Smallest` (the smallest exact type of all: palettes, gray of 1 to 4 bits, one transparent colour, 8 bits for 16-bit input that needs no more) |
| `MaxColors` | null | with `Palette`: 1 to 256; a picture with more colours is reduced to a palette of so many (an animation to one palette for all its pictures). Null: more than 256 are refused |
| `Dither` | `None` | how a reduced picture is drawn: `None`, `Ordered` (8x8 pattern, as strong as the palette's colours are apart), `FloydSteinberg` |
| `BitDepth` | 0 | bits a sample; 0 = the input's, or the fewest for `Palette` and `Smallest`; 1, 2, 4 for `Gray` and `Palette`, 8, 16; rounded to the nearest level |
| `Interlaced` | false | Adam7 |
| `Filter` | `Adaptive` | per-row filter choice, or a fixed filter |
| `InputFormat` | `Rgba8` | `Rgba16` writes 16-bit samples |
| `TextChunks` | null | key / value pairs written as tEXt (Latin-1) or iTXt (UTF-8) |
| `IccProfile`, `Exif`, `Xmp`, `DotsPerInch` | none | metadata chunks |
| `ExtraChunks` | null | any other chunks (gAMA, sRGB, cICP, tIME, private ones ...) as type and data |
| `BlockSize` | `ZlibCompressorGpu.DefaultBlockSize` | bytes per independent deflate block |
| `Zlib` | null | compress as zlib does, with the settings of a `DeflateEncodeOptions` (below), instead of `CompressionLevel` and `BlockSize` |

With `Zlib` a picture's data are one stream in one IDAT chunk, the very bytes zlib writes for the same scanlines: smaller files, for more time. `new() { Level = 6, Strategy = DeflateStrategy.Filtered }`
is what libpng does by default. For photos the strategies matter more than the level: a 512x512 photo with Paeth filters has 378 KB at level 6, 362 KB with `Filtered`, and 358 KB with `Rle`,
which is also the fastest.

`EncodeAnimationAsync(pictures, width, height, count, options)` writes an animated PNG from pictures stored one after the other. They are the frames as they are
shown; the file has of each only the rectangle that differs from the one before. More options for it:

| `PngEncodeOptions` | Default | |
|---|---|---|
| `LoopCount` | 0 | how often the frames play, 0 = forever |
| `FrameDelayMs`, `FrameDelaysMs` | 100, null | one time for all frames, or one for each |
| `FrameDisposals`, `FrameBlends` | null | with either, the pictures are written whole and drawn by these rules |
| `SeparateDefaultImage` | false | the first picture is not a frame but what programs without animation show |

Checked by an independent host PNG reader and by Pillow decoding our files to the source pixels; animations by the host reader, frame by frame, and by ffmpeg.

## JPEG

`JpegDecoderGpu` decodes baseline, extended sequential and progressive (spectral selection and successive
approximation) JPEGs: grey, YCbCr in every common subsampling (4:4:4, 4:2:2, 4:2:0, 4:4:0, 4:1:1), Adobe CMYK / YCCK /
RGB, restart intervals, and reports the EXIF orientation. It
follows libjpeg-turbo's arithmetic (ISLOW IDCT, fancy upsampling, fixed-point colour conversion), so the pixels are
**bit-exact** with libjpeg-turbo. Corrupt or truncated files throw `ImageDecodeException` with the reason.

It also reads (held to libjpeg-turbo's samples in the tests; run on the CPU and Velocity so far, the GPUs follow):

- arithmetic coding, sequential and progressive (SOF9, SOF10), with any conditioning;
- 12 bits a sample, and lossless files (SOF3) with 2 to 16 bits, the seven predictors, a point transform and subsampled
  components. `ImageInfo.BitDepth` says how many bits the file has; `PixelFormat.Rgba16` keeps them, `Rgba8` rounds to the
  nearest value. A lossless file without a JFIF or Adobe marker is taken as RGB, as libjpeg-turbo does;
- a height that is only in the DNL marker behind the first scan;
- files without Huffman tables, which mean the standard ones (the frames of Motion JPEG).

| `JpegDecodeOptions` | Default | |
|---|---|---|
| `ApplyOrientation` | false | turn the picture as its EXIF orientation says |
| `NativeSamples` | false | `Rgba16` holds the file's own numbers (0 to 4095 for 12 bits) instead of the full 16-bit range |
| `HighPrecision` | false | `Rgba16`: decode an 8-bit file with 12 bits, for pictures that will be brightened |

Hierarchical files and lossless files with arithmetic coding are refused (libjpeg-turbo reads neither).

How parallel the entropy decoding is depends on the file. Restart markers give one thread each. A scan without them, which is what nearly all programs write, is cut into parts of 128
to 1024 bytes that all start at once and find the right place among themselves (run on CPU and Velocity so far); this covers sequential and lossless files and the first scans of
progressive ones, from 8 KB a scan. Refinement scans and arithmetic coding are one thread for each restart segment, because each of their symbols depends on the ones before it. The
transform and the colours are always one thread for each block and pixel.

Metadata (run on Velocity so far): `ReadMetadataAsync` returns the ICC profile, EXIF, XMP and its extended packet, Photoshop's resources (`Iptc` for the captions in
them), comments and pixel density; `ReadSegmentsAsync` returns marker segments as they are. Only these blobs are read back from the accelerator. To store a picture again with what it said:

```csharp
JpegMetadata said = await decoder.ReadMetadataAsync(fileBytes);
DecodedImage image = await decoder.DecodeAsync(fileBytes, options: new() { ApplyOrientation = true });
byte[] smaller = await encoder.EncodeAsync(image.Pixels, image.Info.Width, image.Info.Height,
    new JpegEncodeOptions { Quality = 75 }.WithMetadata(said, upright: true));   // upright: the pixels are turned already
```

`JpegEncoderGpu` follows libjpeg-turbo too (colour conversion, downsampling, ISLOW forward DCT, quantization, the
Annex K Huffman tables), so its files are **byte-identical** with libjpeg-turbo for the same pixels and settings:

| `JpegEncodeOptions` | Default | |
|---|---|---|
| `Quality`, `ChromaQuality` | 90, the same | 1 to 100 (libjpeg's quality scaling) |
| `Subsampling` | `Yuv420` | `Yuv444`, `Yuv422`, `Yuv420`, `Yuv440`, `Yuv411`, `Yuv441`, `Yuv410`, `Gray` |
| `SamplingFactors` | null | 1 to 4 across and down for each component, in place of `Subsampling` |
| `Progressive` | false | libjpeg's progressive scan script |
| `OptimizeHuffman` | false | per-image Huffman tables |
| `Scans` | null | a scan script of your own (cjpeg's `-scans`) |
| `RestartInterval`, `RestartRows` | 0 | MCUs, or rows of MCUs, between restart markers; for speed they only matter with arithmetic coding |
| `Arithmetic` | false | arithmetic coding (SOF9, SOF10): smaller files that browsers do not read; `LuminanceConditioning`, `ChrominanceConditioning` |
| `Precision` | 8 | 12 bits, or 2 to 16 in lossless files |
| `Lossless` | false | SOF3: every sample comes back; `Predictor` 1 to 7, `PointTransform` |
| `InputFormat`, `InputColors`, `NativeSamples` | `Rgba8`, `Rgb`, false | 16 bits a channel; CMYK, YCbCr or YCCK; samples of the file's own depth |
| `Colors` | `Auto` | store RGB, YCbCr, gray, CMYK or YCCK |
| `QuantTables`, `QuantSlots` | null | one to four tables of your own (`JpegQuantTables` has the standard ones and libjpeg's scaling), and which component uses which |
| `BaselineQuantTables` | true | false: steps above 255 at the lowest qualities (extended files) |
| `Smoothing` | 0 | 1 to 100, for dithered pictures (cjpeg's `-smooth`) |
| `ExifOrientation` | 1 | written as an EXIF APP1 segment when not 1 |
| `Exif`, `Xmp`, `ExtendedXmp`, `Photoshop`, `IccProfile`, `Comments`, `ExtraSegments` | null | metadata; `WithMetadata` takes all of it from another file |
| `Density`, `DensityUnit`, `JfifHeader`, `AdobeMarker` | 1:1, none, as libjpeg | the JFIF header and the Adobe marker |

Huffman coded scans of 512 blocks and more are coded by many threads, with or without restart markers (on Velocity and the CPU so far, 2026-12-24): each thread takes some 16 blocks, the lengths of
all codes are added up, and every code goes straight to its place. The file is the same as from one thread. Arithmetic coding is one thread for each restart segment.

147 files of libjpeg-turbo 3.2.2 with these options are matched byte for byte (on Velocity so far; the GPUs follow for everything but the first four kinds of subsampling,
`Progressive`, `OptimizeHuffman`, `RestartInterval` and `ExifOrientation`, which have run everywhere). The transform is libjpeg's accurate integer one; its two older ones (`-dct fast`,
`-dct float`) are left out, they are less exact and no faster here.

A lossless file is coded all at once: the place of every code follows from the lengths of those before it. The other kinds are one GPU thread for each restart
segment, so restart markers (`RestartRows = 1`) are what lets a large picture be coded in parallel.

## WebP

`WebPDecoderGpu` decodes lossless (VP8L) and lossy (VP8, with ALPH alpha) stills and animations, including animations
that mix lossy and lossless frames. Beyond `DecodeAsync`: `ReadFileInfoAsync`, `ReadMetadataAsync` (ICC, EXIF, XMP),
`ReadFramesAsync` (rectangles, durations, disposal, blending), `DecodeFrameAsync(k)` (the canvas while frame k is
shown) and `DecodeAlphaAsync`. Lossy decode is bit-exact with libwebp on 168 fixtures (the VP8 data goes through
`Vp8FullKeyframeDecoderGpu`, then libwebp's fancy upsampling and colour matrix in `WebPYuvToRgbaGpu`).

`WebPLosslessEncoderGpu` writes VP8L: palette, subtract-green, predictor and cross-colour transforms chosen by
estimated size, LZ77 with a colour cache, meta prefix codes for images whose tiles differ. The tokeniser
(`Vp8lTokenizeParallel`: every position's hash-chain candidates, best copy and colour-cache hit in parallel), the token
writer and the per-tile histograms run in parallel with the same bytes as the serial versions; on CUDA (RTX 4070) the
frames of a 512x352 q80 animation went from 4.26 s to 0.24 s each. `WebPEncodeOptions`:
`Quality` (effort, 0 to 100, default 75), `Exact` (default true: keep the RGB under transparent pixels), `IccProfile`,
`Exif`, `Xmp`. With `Method` (0 to 6) or `NearLossless` set, the encode instead runs a port of libwebp 1.6.0's own VP8L
encoder (every decision on the device) and the file is **byte-identical** with `cwebp -lossless -q Quality -m Method`
(`-exact`, `-near_lossless`): 1,039 fixture files on every backend. Also `EncodeAnimationAsync` (one RGBA view and one `ImageFrameInfo` per frame: rectangle, duration,
disposal, blending; `WebPAnimationEncodeOptions` adds the loop count and background colour) and
`EncodeAlphaAsync`, which writes the ALPH chunk payload of a lossy file (`WebPAlphaEncodeOptions`: filter none /
horizontal / vertical / gradient or automatic, compression, effort, `ExactFilterChoice`: with the automatic filter at
effort 50 and above the plane is coded with each of the four filters and the smallest kept (the default); false picks the
filter from a fast estimate and codes once, as libwebp's default does). The output decodes to exactly the input pixels in
libwebp and in our decoder. With `WebPAlphaEncodeOptions.Method` (0 to 6) or `AlphaQuality` below 100 (libwebp's lossy
alpha levels), the payload is libwebp's own ALPH coding instead, byte-identical with libwebp 1.6.0 for every filter,
method and quality (1,016 payloads).

The libwebp-exact path (lossless with `Method`, ALPH with `Method`) records its launches and replays them paced. Its
diagnostics: `WebPLosslessEncoderGpu.LibwebpProfiling` with `LibwebpProfileLines()` / `LibwebpProfileReset()` (per-stage
time and operation counts; slower while on) and `LibwebpReplayPacing` (flush / wait every N operations, default 256 / 1024).
`WarmUpLibwebpAsync(method)` prepares it ahead of a first encode.

A second `EncodeAnimationAsync(frames, width, height, durationsMs, options, animation)` takes full-canvas frames and makes
libwebp's lossless WebPAnimEncoder decisions: exact change rectangles, disposal by the smaller rectangle, blending when
it can reproduce the frame, dropped repeats, key frames between `KeyframeMin` and `KeyframeMax` (`WebPAnimEncoderOptions`;
null = Pillow's lossless defaults 9 / 17) and a lone frame written as a still. With `Exact = false` (libwebp's default) a
transparent pixel takes its predicted colour, so the RGB under alpha 0 is not preserved, and each tile's predictor mode
is chosen the way libwebp 1.6.0 does at method 4 (all 14 modes scored on the tile's residual histograms against the
histograms of the tiles before it); on 25 frames of a 512x352 clip that animation went from 3,772,426 to 3,415,440 bytes
(libwebp: 3,240,800). The VP8L bytes are ours, so these files are not byte-identical with libwebp's.

`WebPLossyEncoderGpu` is a port of libwebp 1.6.0's lossy encoder (methods 0 to 6: RD_OPT_NONE, the RD loop and the
trellis). For the same pixels and settings its files are **byte-identical** with libwebp's:

| `WebPLossyEncodeOptions` | Default | |
|---|---|---|
| `Quality` | 75 | 0 to 100 (Pillow passes 80) |
| `Method` | 4 | 0 to 6, as libwebp's `method` |
| `Segments` | 4 | 1 to 4 groups of macroblocks with their own quantizer and filter (`segments`) |
| `SnsStrength` | 50 | 0 to 100, how far their quantizers move apart (`sns_strength`) |
| `FilterStrength` | 60 | 0 to 100, the deblocking filter (`filter_strength`); 0 writes VP8 profile 2 |
| `FilterSharpness` | 0 | 0 to 7 (`filter_sharpness`) |
| `StrongFilter` | true | false: the simple filter, luma only (`filter_type`) |
| `AutoFilter` | false | tries the filter strengths and takes the one most like the source (`autofilter`) |
| `Passes` | 1 | 1 to 10 passes over the picture (`pass`) |
| `TargetSize`, `TargetPsnr` | 0 | a size in bytes or a PSNR in dB to come near to, one step a pass (`target_size`, `target_PSNR`) |
| `MinQuality`, `MaxQuality` | 0, 100 | the bounds of that search (`qmin`, `qmax`) |
| `Partitions` | 1 | 1, 2, 4 or 8 token partitions (`partitions` 0 to 3); methods 3 to 6 write several only with `LowMemory`, as in libwebp |
| `PartitionLimit` | 0 | 0 to 100, quality given up to keep the prediction modes below the format's 512 KB (`partition_limit`) |
| `SmoothSegments`, `Dithering` | false | `preprocessing` 1 and 2 |
| `SharpYuv` | false | the slower colour conversion that keeps thin coloured lines (`use_sharp_yuv`) |
| `EmulateJpegSize` | false | quality counts as in a JPEG encoder (`emulate_jpeg_size`) |
| `LowMemory` | false | methods 3 to 6 with statistics passes in place of the token loop (`low_memory`) |
| `Exact` | false | false runs libwebp's transparent-area cleanup |
| `Alpha` | null | how the ALPH chunk is coded (`WebPAlphaEncodeOptions`) |
| `IccProfile`, `Exif`, `Xmp` | null | written verbatim in libwebp's still layout (RIFF, VP8X, ICCP, ALPH, VP8, EXIF, XMP); pass EXIF without the `Exif\0\0` prefix, as Pillow's still save does |

`WebPLossyEncodeOptions.ForPreset(preset, quality)` gives the settings of libwebp's presets (picture, photo, drawing, icon, text).
`WebPRgbaToYuvGpu.ConvertAsync` makes the planes alone, with noise or sharp when asked. The tests compare 1500 encodes with single
settings and random combinations and 1508 pictures with presets and conversions with libwebp's files.

A picture with transparency is written as RIFF + VP8X + ALPH + VP8: the VP8 chunk is byte-identical with libwebp's.
With `Alpha` = null the alpha plane goes through this library's default lossless coder (the same plane, different ALPH
bytes). With `Alpha.Method` set (libwebp's alpha coding; `AlphaQuality` below 100 for its lossy alpha levels) the ALPH
chunk is libwebp's too and the whole file is byte-identical (145 transparent fixtures; with Pillow's alpha options this
is what Pillow and ComfyUI write). `WarmUpAsync(options)` prepares exactly what an encode with those options uses,
libwebp's alpha coding and the first dispatches included.

`WebPLossyEncoderGpu.EncodeAnimationAsync` (managed, `TypedArray` and `ArrayView1D` overloads) takes full-canvas RGBA8
frames and per-frame durations and makes libwebp 1.6.0's WebPAnimEncoder decisions frame for frame: change rectangles,
disposal, blending (similar 8x8 blocks made transparent), dropped frames whose durations merge into the previous one, key
frames between `KeyframeMin` and `KeyframeMax` (null = Pillow's lossy defaults 3 / 5) and a lone frame written as a still.
`WebPAnimEncoderOptions` also carries the loop count, the background colour and the ICCP / EXIF / XMP chunks (EXIF is
written exactly as given). Against Pillow 13 / libwebp 1.6.0 on 26 fixtures, 19 files are byte-identical and the 7 whose
frames carry transparent pixels are identical except for their ALPH chunks with the default alpha coder; with libwebp's
alpha coding (`Alpha.Method`) the whole file matches (SpawnGen's LTX clips are byte-identical with ComfyUI's Save
Animated WEBP).

The mode decisions of the macroblock walk run in parallel: `PickBestIntra4`, `PickBestIntra16` and `PickBestUV` each use a
thread group per macroblock with a lane per mode, and one lane keeps libwebp's choice, so the files do not change. On
512x352 q80 frames (CUDA, RTX 4070) the Intra4 stage went from 334 to 87 ms per frame, Intra16 from 238 to 89 ms and UV
from 103 to 41 ms.

## AVIF

`AvifDecoderGpu` decodes AVIF stills and image sequences: the AV1 pictures by `Av1DecoderGpu` (every profile: 4:0:0, 4:2:0, 4:2:2, 4:4:4 with 8, 10 or 12 bits, film grain),
alpha pictures of their own depth and range, colours that were multiplied with alpha (they come out straight), grids of up to 256 cells, layered pictures (the operating point
and the layer the file names).

```csharp
using var avif = new AvifDecoderGpu(accelerator);
await avif.WarmUpAsync();                                                    // optional: in a browser the AV1 kernels take tens of seconds the first time
DecodedImage picture = await avif.DecodeAsync(fileBytes);                    // RGBA8
DecodedImage deep = await avif.DecodeAsync(fileBytes, PixelFormat.Rgba16);   // keeps 10 and 12 bits
AvifFileInfo facts = await avif.ReadFileInfoAsync(fileBytes);                // chroma format, colour description, grid, clean aperture, gain map ...
AvifMetadata blocks = await avif.ReadMetadataAsync(fileBytes);               // ICC, EXIF, XMP
```

- The pixels are those stored. `ImageInfo.Orientation` says how the file wants them turned (its irot and imir boxes as an EXIF orientation; the EXIF block's own does not
  count in AVIF), and `AvifFileInfo.CleanAperture` which part is to be shown. `AvifDecodeOptions { ApplyTransforms = true }` does all that on the accelerator.
- Colours are converted with the matrix, range and primaries of the file's colr box, or else of the AV1 stream, chroma interpolated linearly, each value rounded to the
  nearest. libavif converts in 8 bits and is a few steps away from that. Profiles and transfer curves are not applied: a PQ or HLG picture stays one
  (`AvifFileInfo.TransferCharacteristics` 16 or 18), unless a display or a curve is asked for (below).
- Sequences: `ReadFramesAsync`, `ReadLoopCountAsync` (0 = without end, -1 = the file does not say), `DecodeFrameAsync` (from the last key frame before it) and
  `DecodeFramesAsync` in one pass.
- The compressed file is read by the host in every overload, like AV1 packets; the pixels stay on the accelerator, or in JS with the `TypedArray` overloads.
- Files with 16 bits a sample hold two or more pictures and an expression that makes one of them (a 'sato' item): it is computed when the file prefers it, `ImageInfo.BitDepth` is 16 then, and
  `PixelFormat.Rgba16` has all the bits. That costs as many AV1 decodes as there are pictures; `AvifDecodeOptions { PrimaryItemOnly = true }` takes the plain one, with 8 to 12 bits. An expression
  that is not known here (another version, an unknown operator, an input of another codec) is passed over for the plain picture.
- Constant luminance (matrices 10 and 13), ICtCp (14) and IPT-C2 (15) go through the transfer curve and back; where a file names the matrix but no curve, BT.2020's, sRGB's and PQ are taken.
- Y'D'zD'x (11) gives X, Y and Z where the file says so with its primaries (10), as H.273 has it.
- Not decoded: items of other codecs (`NotSupportedException`).

A file with a gain map (`AvifFileInfo.HasGainMap`) holds two pictures in one: the base, mostly for SDR displays, and what makes the picture for brighter ones of it. Say which display it is for:

```csharp
// a display that shows four times SDR white (log2 = 2); PQ in BT.2020, 16 bits
var options = new AvifDecodeOptions { DisplayHeadroom = 2, OutputPrimaries = 9, OutputTransfer = 16 };
DecodedImage bright = await avif.DecodeAsync(fileBytes, PixelFormat.Rgba16, options);
double? applied = (await avif.ReadFileInfoAsync(fileBytes, options)).AppliedHeadroom;   // 2, or the most the file has
AvifGainMapInfo? map = await avif.ReadGainMapInfoAsync(fileBytes);                       // its numbers; DecodeGainMapAsync: its picture
```

- Without `DisplayHeadroom` the base picture comes out as it is stored. With it and without `OutputPrimaries` and `OutputTransfer`, the result has the base picture's colours when it is that one,
  else those the file has for the other; `ReadFileInfoAsync` with the same options says which. Light a curve cannot hold is cut off: ask for PQ (16) or HLG (18) to keep what is above SDR white.
- Files without a gain map take the options too: `DisplayHeadroom = 0, OutputTransfer = 13` makes sRGB of a PQ picture, cut off at SDR white, without tone mapping.
- Each value is the nearest to the exact one, white of an SDR picture being 203 nits as in libavif, which computes in floats and is a step beside it here and there, in 16 bits more for a dark
  colour beside a bright one. A map smaller than the picture is interpolated between the middles of its samples, where libavif pins its corners to the picture's: along strong edges the two
  differ. A picture whose colours only an ICC profile describes cannot have its gain map applied (`NotSupportedException`).

`AvifEncoderGpu` writes stills and animations from RGBA8 or RGBA16 (`InputFormat`) with straight alpha, by the AV1 encoder that makes this library's AV1 videos:

```csharp
using var encoder = new AvifEncoderGpu(accelerator);
await encoder.WarmUpAsync();                                                 // optional, as above; WarmUpAsync(animations: true) for those too
byte[] file = await encoder.EncodeAsync(rgba, width, height, new AvifEncodeOptions { Quality = 70 });
int length = await encoder.EncodeAsync(rgbaView, width, height, outputView);  // pixels and file on the accelerator
byte[] moving = await encoder.EncodeAnimationAsync(frames, width, height, frameCount, new AvifEncodeOptions { FrameDelayMs = 40, LoopCount = 0 });
```

- `Quality` 0 to 100 (75) and `AlphaQuality` (as `Quality` unless given) are libavif's scale: the quantizers of AV1 encoders from 63 down. With 100 the YUV samples come back exactly,
  and only what the way from RGB to them rounds is lost.
- `Lossless` brings every pixel back, also the colours of transparent ones: the file holds R, G and B themselves in 4:4:4. `MatrixCoefficients` 16 (YCgCo-Re) with a `BitDepth` two bits above
  that of the colours makes such files smaller, for readers with libavif 1.1 or newer.
- `BitDepth` 10 or 12, for pictures of high dynamic range (with `ColorPrimaries` 9, `TransferCharacteristics` 16 and `MatrixCoefficients` 9, for example) and smoother gradients. `Chroma`
  `Yuv444` keeps the colours' whole resolution, for screens, text and thin coloured lines.
- `GridColumns` and `GridRows` cut a still picture into pictures of the same size that are coded by themselves; 0 takes as few as readers of the AVIF Baseline Profile need (8192x4352 pixels
  each at most).
- By default the picture becomes 4:2:0 in the full range with BT.601's matrix, as libavif writes it, each value the exact one rounded to the nearest. Chroma beside transparent pixels
  is made of the visible ones only. A grey picture is written without chroma and comes back grey (unless its ICC profile is one for RGB), an opaque one without alpha.
- `Orientation` (or the one in the `Exif` block, which AVIF readers ignore there) becomes the file's rotation and mirroring boxes. `ColorPrimaries` and
  `TransferCharacteristics` say what the pixels are, for example 12 and 13 for Display P3; nothing is converted. `IccProfile`, `Exif` and `Xmp` are written as they are.
- Animations code each frame against the one before; a new scene starts with a key frame. `FrameDelaysMs` gives each frame its own time, `LoopCount` 0 means forever.
  The first frame is also there as a still picture for readers without animations.
- `BitDepth` 16 with `Lossless` and `InputFormat` `Rgba16` keeps all 16 bits: the file holds the upper 12 and the lower 4 as two pictures and says how to add them (a sample transform, as
  libavif writes them). Readers that do not know that show the 12 bits.
- `FilmGrainIso` lets readers add the noise a camera at that ISO sensitivity has, for a few bytes: it hides what coding smooths out. `FilmGrain` takes an `Av1FilmGrainTable` instead, which reads
  libaom's grain table files (`Parse`) or holds parameters of one's own. Not with `Lossless`.
- `DenoiseLevel` (1 to 50) takes the picture's own noise out before it is coded, a deviation of a fifth of the level in 8-bit samples, and has readers add film grain that looks the same: a
  noisy photograph becomes much smaller. Not with `Lossless` or the two options above.
- `TileSize` (1 to 64 superblocks of 64x64, 4 by default): larger tiles make smaller files that take longer to encode and to decode.
- `LayerQualities`, up to three numbers such as `[20, 50]`, puts rougher pictures in front of the whole one, each coded as what it adds to the one before. All first ones come first in the
  file (alpha, then colours), so that a reader that shows them has a picture early on a slow line. The file is somewhat larger than without.
- `Chroma` `Yuv422` halves the colours' resolution across alone. None of AVIF's own profiles has it (it is of AV1's Professional profile), so not every reader shows such a file.

`EncodeWithGainMapAsync` puts a second picture of the same thing into the file, for brighter displays, say: every reader shows the first one, and one that knows gain maps (ISO 21496-1) makes
the second of it, or something between the two for a display between them.

```csharp
// an sRGB picture for SDR displays, and the same as PQ in BT.2020 with 16 bits a colour for HDR ones
byte[] both = await encoder.EncodeWithGainMapAsync(sdrRgba, hdrRgba16, width, height,
    new AvifEncodeOptions { Quality = 80 }, new AvifGainMapOptions { AlternatePrimaries = 9, AlternateTransfer = 16, Quality = 80 });
```

- `AvifGainMapOptions` says what the second picture's pixels are and how the map is stored: `Scale` 2 makes it half as wide and high, `Monochrome` keeps one gain for all three colours. Both
  make the file smaller and the second picture less exact.
- `BaseHeadroom` and `AlternateHeadroom` are how bright a display must be for each picture, as log2 over SDR white. Without them they follow from the brightest spots of the two.
- The first picture may also be the HDR one and the second the one for SDR displays.
- A finished map, from another file, say, goes in with its `AvifGainMapInfo` (`ReadGainMapInfoAsync` and `DecodeGainMapAsync` give both).

## GIF

`GifDecoderGpu` decodes 87a / 89a files: LZW on the accelerator (frames in parallel, in memory-bounded batches),
interlaced frames, transparency, disposal methods, and the NETSCAPE loop count. `DecodeFrameAsync(k)` returns the full
canvas while frame k is displayed, `DecodeFramesAsync` every canvas in one pass; `ReadFramesAsync` lists the frames.

`GifEncoderGpu` quantizes (see [Palettes](#palettes); optional dithering, alpha threshold) and LZW-encodes stills and
animations. `GifEncodeOptions`: `MaxColors` (256), `Dither`, `AlphaThreshold` (128), `LoopCount` (0 = forever),
`FrameDelayMs` / `FrameDelaysMs`, `FrameDisposals`, `FullFrames`, `Interlaced`. Pillow decodes our files to the same pixels;
the quantizer's PSNR is compared with Pillow's median cut.

A frame after the first is only the rectangle that has changed, and unchanged pixels in it may be transparent: whichever is
shorter for frames that keep all their colours; in quantized ones when an eighth or more is unchanged, and then the palette
serves only the pixels that change. The pictures shown are the same. Against full frames, by the reference encoder: a ball
that crosses a photo 28 % of the bytes, one on a plain background 69 %. `FullFrames` writes every frame whole.

## BMP

`BmpDecoderGpu` reads every layout: 1, 2, 4 and 8 bits with a palette, 16, 24 and 32 bits, any masks, 64 bits (GDI+'s fixed-point linear light, which comes out as sRGB), RLE4 and RLE8,
bottom-up and top-down; OS/2's files with headers of any length, RLE24, Huffman coding (fax group 3) and arrays of bitmaps, of which it takes the first; and JPEG and PNG files inside a BMP.
All 86 readable files of Jason Summers' [BMP Suite](https://entropymine.com/jason/bmpsuite/) and of our own additions come out right. Channels of more than 8 bits keep them with
`PixelFormat.Rgba16`. `ReadMetadataAsync` returns the colour profile (or the name of its file) and the resolution; the profile is not applied.

`BmpEncoderGpu` with `BmpEncodeOptions`:

| Option | Default | |
|---|---|---|
| `Format` | `Bgra32` | `Bgra32`, `Argb1555`, `Argb4444` keep alpha; `Bgrx32`, `Bgr24`, `Rgb565`, `Rgb555` drop it; `Indexed8`, `Indexed4`, `Indexed1` have a palette of up to 256, 16 and 2 colours |
| `MaxColors`, `Dither` | null, `None` | formats with a palette: reduce a picture that has more colours ([Palettes](#palettes)); without it such a picture is refused |
| `Compressed` | false | RLE for `Indexed8` and `Indexed4`, with the shortest codes there are for each 255 pixels of a row |
| `TopDown` | false | the first row of the file is the top one; not with `Compressed` |
| `DotsPerInch` | 72 | 0: the file does not say |
| `IccProfile` | null | goes into the file, with a V5 header; the samples are not changed |

Pillow and ffmpeg read the reference files that the tests compare byte for byte (`Argb4444`: ffmpeg only, Pillow does not know it). RLE needs a backend whose threads may
store anywhere, and palettes need atomics: neither is on WebGL.

## Palettes

PNG (`MaxColors`), GIF and BMP (`MaxColors`) share one search for the palette. A picture that has no more colours than the palette may have keeps them exactly. Otherwise
k-means finds the palette with the least squared error, on the accelerator: it starts with one colour, doubles them until there are enough, moves those that are worth least to
where the error is largest, and ends with rounds over the pixels themselves. Colours with alpha are compared as they look over black and over white; opaque pixels stay opaque
and transparent ones transparent. Every backend finds the same palette. PSNR at 256 colours, Pillow's best palette (median cut improved by its k-means; its octree
where there is alpha) and ours: a cartoon frame 37.1 and 38.4 dB, a photo of grass 41.6 and 42.5 dB, a picture with soft edges 33.5 and 40.4 dB.

## PSD and PSB (Photoshop)

### Read

```csharp
using var psd = new PsdDecoderGpu(accelerator);
DecodedImage picture = await psd.DecodeAsync(fileBytes);                 // the merged picture, as ImageDecoderGpu gives it
PsdFileInfo file = await psd.ReadFileInfoAsync(fileBytes);               // colour mode, channels, layers: no pixels are read
await psd.DecodeLayersAsync(fileBytes, async (layer, pixels) =>
{
    // layer.Name, Left, Top, Blend, Opacity, Visible, Group ...; pixels.Pixels = its own rectangle, lowest layer first
}, want: layer => layer.Visible);
```

`PsdDecoderGpu` reads both versions (PSB is the one for sides of up to 300,000 pixels), 1, 8, 16 and 32 bits a sample, every colour mode and every compression. A file may lie on
the accelerator, in managed memory or in a JS typed array; only the part with the wanted samples goes to the accelerator.

- `ReadFileInfoAsync`: the canvas, and of every layer its name, rectangle, blend mode, opacity and fill opacity, whether it shows, is clipped or locked, the group it is in
  (`Kind`, `Group`), its number, its masks with density and feather, its channels, and the names of its other blocks ("TySh" is text, "SoLd" a smart object, "lfx2" effects).
- `DecodeAsync`: the merged picture. Photoshop can leave it out of a file (`HasMergedPicture` is false then, and mostly white comes out).
- `DecodeLayerAsync`, `DecodeLayersAsync`: the pixels of layers as they are stored, without opacity, masks, effects or blending. Text, shapes and smart objects have
  the pixels that Photoshop rendered; groups and adjustments have none (`HasPixels`).
- `DecodeChannelAsync`: the samples of one channel in the file's own depth: masks (-2, and -3 where a drawn and a vector mask are joined), saved selections, spot colours.
- `ReadMetadataAsync`: ICC profile, EXIF, XMP, resolution, and every other resource.

Colours: RGB is taken as sRGB, CMYK as ink that takes light away, Lab is converted, 32 bits are linear light and get the sRGB curve. Profiles are not applied. Photoshop lays the
merged picture of a document with transparency on white; that is taken back. Duotone and multichannel pictures come as the gray of their first channel. Layers, samples and
colours are those of psd-tools on 647 of its 648 test files (it cannot read the last one itself), exactly for whole numbers and within 1 for Lab and 32 bits. Pixels are not available on WebGL (scatter stores), the facts are.

### Write

```csharp
using var psd = new PsdEncoderGpu(accelerator);
byte[] file = await psd.EncodeAsync(new PsdDocument
{
    Width = 640, Height = 480,
    Layers = new[]                                                        // the lowest first
    {
        new PsdLayer { Name = "Background", Width = 640, Height = 480, Rgba = background, HasAlpha = false },
        new PsdLayer { Kind = PsdLayerKind.GroupEnd },                    // a group: its lower end, its layers, its upper end with name and blend mode
        new PsdLayer { Name = "Logo", Left = -20, Top = 30, Width = 200, Height = 80, Rgba = logo, Blend = PsdBlendMode.Multiply, Opacity = 200 },
        new PsdLayer { Name = "Marks", Kind = PsdLayerKind.OpenGroup, Blend = PsdBlendMode.PassThrough },
    },
    Composite = new PsdComposite { Rgba = merged },                       // the picture that programs without layers show
});
```

`PsdEncoderGpu` writes PSD files and PSB files (`LargeDocument`: sides of up to 300,000 pixels instead of 30,000), with up to 8192 layers or none. RGB documents of 8 bits take RGBA8
pixels (`Rgba`, or `RgbaView` on the accelerator). Every other document takes `Samples` (`SamplesView`): the samples of its colour mode as the file has them, without a conversion,
then one of transparency, pixel after pixel:

| `ColorMode` | `BitDepth` | Samples of a pixel | Layers |
|---|---|---|---|
| `Rgb` | 8, 16, 32 | red, green, blue, transparency | yes |
| `Grayscale` | 8, 16, 32 | gray, transparency | yes |
| `Cmyk` | 8, 16 | four inks (0 is full ink), transparency | yes |
| `Lab` | 8, 16 | L, a, b, transparency | yes |
| `Duotone` | 8 | gray, transparency; the inks are in `ColorModeData` | yes |
| `Indexed` | 8 | a number in `Palette`; `TransparentIndex` shows nothing | no |
| `Bitmap` | 1 | one byte, under 128 is black | no |
| `Multichannel` | 8, 16 | none: the channels are in `Channels` | no |

16 bits are little endian, 32 bits are floats of linear light.

- **Layers** have a name (kept whole, Unicode), a rectangle that may lie partly or wholly off the canvas, a blend mode, opacity and fill opacity, and flags (`Visible`, `Clipped`,
  `TransparencyProtected`); a `Mask` with its density and feather, and a `JoinedMask` for layers with a vector mask too. What the writer has no name for (text, adjustments, effects) goes in as
  it is with `Blocks`. Grain extract and grain merge, which the format has no key for, are written as normal.
- **Channels** of the merged picture beyond its colours: saved selections, masks and spot colours (`Channels`, 56 in all with the colours). `PsdComposite.HasAlpha` adds transparency; in RGB
  and gray the colours are then laid over white, as Photoshop stores them.
- **Compression**: `LayerCompression` and `CompositeCompression`, one of `Raw`, `Rle`, `Zip`, `ZipPrediction`. By default as Photoshop: run lengths at 8 bits; at 16 and 32 bits zlib with
  prediction for layers and none for the merged picture. `CompressionLevel` is that of zlib (0 to 4).
- **Metadata**: `DotsPerInch`, `IccProfile`, `Exif`, `Xmp`, and any other in `Resources` and `Blocks`.

`EncodeAsync(doc)` gives a managed array, `EncodeToUint8ArrayAsync(doc)` a `Uint8Array` in a browser, and `EncodeAsync(doc, outputView)` writes to the accelerator and returns the length
(`GetMaxEncodedSize(doc)` bytes are always enough). A file is at most 2 GB. The writer does not compose layers: the merged picture is yours. `PsdDecoderGpu` and psd-tools read back
every sample, fact and block. (Pillow's PSD plugin is no judge: it takes the channels of layers in the wrong order.) Not on WebGL (scatter stores).

## BCn textures

`BcnDecoderGpu` decodes and `BcnEncoderGpu` encodes every BCn format:

| `BcnFormat` | Holds | Pixels |
|-------------|-------|--------|
| `Bc1`, `Bc1Alpha` | colour in 4 bits a pixel; `Bc1Alpha` also transparent pixels (alpha below 128, written as black) | RGBA8 |
| `Bc2`, `Bc3` | colour as BC1, and alpha: 4 bits a pixel (BC2), or 8 steps between two values (BC3) | RGBA8 |
| `Bc4`, `Bc5` | one or two channels | RGBA8 (red, green) |
| `Bc4Signed`, `Bc5Signed` | the same from -1 to 1, for example normal maps | RGBA8, signed bytes |
| `Bc7` | colour and alpha in 8 bits a pixel, the best for RGBA8 | RGBA8 |
| `Bc6hUnsigned`, `Bc6hSigned` | 16-bit float colour without alpha in 8 bits a pixel (HDR) | RGBA16F |

BC6H has functions of its own, because its pixels are 16-bit floats, 8 bytes each: `EncodeHalfAsync(rgba16f, width, height, format)`,
`DecodeHalfAsync(blocks, format, width, height)`, and the launchers `EncodeHalf` / `DecodeHalf` with two `uint` a pixel. An array of `Half` goes
in through `MemoryMarshal.AsBytes`. Infinity is stored as the largest 16-bit float, and the unsigned format stores 0 for what is below it.

For the others `EncodeAsync(rgba, width, height, format)` and
`DecodeAsync(blocks, format, width, height)` have managed and `TypedArray` overloads; `Encode` / `Decode` take
`ArrayView1D` buffers and are synchronous launchers. Sizes that are not a multiple of 4 repeat the edge pixels.
The decoder is bit-exact with texture2ddecoder (29 fixtures). The BC1, BC3, BC4 and BC5 encoder is byte-identical with
etcpak 0.9.15 (19 fixtures), the BC7 encoder with bc7enc (at its default settings; for the others, and for bc7e's, see below).

BC6H, BC2 and the signed formats decode as Microsoft's DirectXTex does, bit for bit (every BC6H mode and the reserved ones; only the colours
of BC2 are cut, as in BC1 and BC3, where DirectXTex rounds them). The BC6H encoder tries all 14 modes with the four likeliest partitions; on
six pictures (HDR photos, ramps, negative values) it is 0.4 to 1.6 dB closer than DirectXTex's encoder, by DirectXTex's own measure (squared
differences of the floats' bit patterns). A block of one colour is stored without loss.

### Better BC1 to BC5 blocks

`EncodeAsync(rgba, width, height, format, options)` with `BcnEncodeOptions` writes the blocks of rgbcx, the encoder of bc7enc_rdo, bit for bit on every backend.
Without options you get etcpak's: one quick look at each block.

| `BcnEncodeOptions` | Default | |
|---|---|---|
| `Level` | 10 | 0 to 18: how much is tried for a colour block |
| `ThreeColors` | on | BC1 from level 5 on: blocks of three colours where they are better |
| `TransparentBlack` | off | BC1 from level 5 on: black pixels may become transparent black, for textures whose alpha nobody reads |
| `Interpolation` | `Exact` | the GPU the texture is for: `Nvidia`, `Amd`, or `Rounded` |
| `ChannelRadius` | 3 | BC4, BC5 and BC3's alpha: how far the ends are searched, 0 to 255; -1 for no search |
| `ChannelModes` | `Both` | the same: blocks of eight values, of six and the two extremes, or either |

`Bc1Alpha` codes the opaque pixels of a block with transparent ones as rgbcx codes a block with black ones; `Bc2` has the colours of `Bc3`, and the signed formats
search as the unsigned ones do. There is also an `EncodeAsync` from device memory to device memory: a high level makes many launches, and it never has more than a few under way.

### BC7 with settings

`EncodeAsync(rgba, width, height, options)` with `Bc7EncodeOptions` writes the blocks of bc7enc for any of its settings, bit for bit on every backend.

| `Bc7EncodeOptions` | Default | |
|---|---|---|
| `UberLevel` | 0 | 0 to 4: how many variations of a block's indices are tried |
| `Perceptual` | on | errors in luma and chroma; off: in red, green and blue, for normal maps and other data. `Bc7EncodeOptions.Linear` also sets the weights for it |
| `Weights` | 128, 64, 16, 32 | what an error in luma, the two chromas and alpha counts (or in red, green, blue and alpha) |
| `Modes`, `MaxPartitions` | all, 64 | the kinds of blocks and how many of the partitions to choose from: fewer are faster |
| `LeastSquares`, `FilterPartitions` | on | improve the ends of each block; skip unlikely partitions |
| `ForceAlpha` | off | code opaque blocks as those with alpha |
| `FewerMode6Ends`, `PlainMode1LastBits`, `LastBitWeight`, `Mode1Weight` to `Mode7Weight`, `SimplePartitionWeight` | off, 1 | blocks with less variety, which compress better afterwards (with GDeflate or zlib) |

### BC7 with all eight modes

`Bc7EncodeOptions` knows the modes 1, 5, 6 and 7. With `Bc7AllModesEncodeOptions` the same methods try all eight and write the blocks of bc7e, Binomial's encoder, bit for bit on every
backend: better pictures for more time.

```csharp
var options = Bc7AllModesEncodeOptions.ForPreset(Bc7EncodePreset.Basic);                    // a picture
var normals = Bc7AllModesEncodeOptions.ForPreset(Bc7EncodePreset.Slow, perceptual: false);  // data
byte[] blocks = await encoder.EncodeAsync(rgba, width, height, options);
```

The presets are `UltraFast`, `VeryFast`, `Fast`, `Basic`, `Slow`, `VerySlow` and `Slowest`. Each setting can be changed with `with`:

| `Bc7AllModesEncodeOptions` | Default (`Slow`) | |
|---|---|---|
| `OpaqueModes`, `AlphaModes` | 0 to 6, 4 to 7 | the modes for blocks without and with alpha (modes 4 and 5 without alpha only when `Perceptual` is off) |
| `Tries` | 1, 1, 1, 2 | how many partitions are tried for mode 0, modes 1 and 3, mode 2 and mode 7 |
| `Partitions` | 16, 64, 64, 64 | from how many they are chosen |
| `UberLevel`, `Variations` | 0, all | 0 to 4: how many variations of a block's indices are tried, and which |
| `LeastSquaresPasses` | 1 | how often the ends of a block are improved |
| `SearchLastBits` | on | try every choice of the ends' last bits |
| `Perceptual`, `Weights`, `AlphaWeightFactors` | on; 128, 64, 16, 256; 1 | how errors are measured, what they count, and other weights for modes 6 and 7 in blocks with alpha |
| `Mode4Channels`, `Mode5Channels`, `Mode4Indices`, `Mode4ColoursWithAlpha`, `Mode5ColoursWithAlpha` | all | which channel may have indices of its own, and which indices are the finer ones |

### Textures that compress better

BCn blocks have a fixed size, but a texture's file is usually compressed once more (Deflate, LZ4, GDeflate, Zstandard). `BcnRateDistortionGpu` changes finished blocks of any encoder so that
this works better: a block takes over runs of bytes from the blocks before it where the error grows little. What it writes is the same as bc7enc_rdo's, bit for bit on every backend, and an
ordinary texture. It takes every format but BC6H.

```csharp
using var encoder = new BcnEncoderGpu(accelerator);
using var reducer = new BcnRateDistortionGpu(accelerator);
await encoder.EncodeAsync(rgba, width, height, Bc7EncodeOptions.Linear, blocks);
await reducer.ReduceAsync(rgba, width, height, BcnFormat.Bc7, blocks, new BcnRateDistortionOptions { Lambda = 1 });   // in place
```

For BC1, `BcnRateDistortionOptions.For(encodeOptions, lambda)` takes over what the blocks were encoded with.

| `BcnRateDistortionOptions` | Default | |
|---|---|---|
| `Lambda` | 1 | what a saved bit is worth in squared error: higher means smaller files and worse pictures; 0.1 to 4 are common. The same value costs BC7 far more than BC1 (on a film frame 2 took 0.9 dB from BC1 and 8.9 dB from BC7): begin lower for BC7, at 0.25 or 0.5 |
| `LookBackBytes` | 128 | how far back a block looks; more is slower in proportion |
| `TwoRuns`, `MovedRuns` | on, off | a block may take over two runs; a run may move to another place in the block (many times slower) |
| `ProtectFlatAreas` | on | keep large areas without detail, such as a sky, nearly as they are |
| `SmoothBlockScale`, `SmoothBlockDeviation` | from `Lambda`, 18 | what errors count more in smooth blocks, and what a smooth block is |
| `MostErrorGrowth`, `KeepExactBlocks` | 10, off | how many times larger a block's error may become; blocks without any error stay |
| `Weights` | 1, 1, 1, 1 | what the channels count (colours and BC7) |
| `BlocksPerPart` | 512 | the picture is done in parts of so many blocks side by side; larger parts are slower and save about 0.1 % |
| `ThreeColors`, `TransparentBlack`, `Interpolation` | as in `BcnEncodeOptions` | what BC1 blocks may be, and how they will be shown |

## Byte compression

Namespace `SpawnDev.Codecs.Compression`. Each class has the managed, `TypedArray` and `ArrayView1D` overloads of
[api.md](api.md) and a `WarmUpAsync`. On WebGL only the shuffle filters run (the others need scatter stores).

| Class | What it does |
|-------|--------------|
| `DeflateEncoderGpu` | zlib's own compressor: zlib, gzip and raw DEFLATE, the same bytes as zlib 1.3.1 for every setting (see below) |
| `DeflateDecoderGpu` | zlib, gzip (all members) and raw DEFLATE, with dictionaries; damaged data throw `InvalidDataException` with the reason |
| `ZlibCompressorGpu`, `DeflateGpu`, `InflateGpu` | zlib and raw DEFLATE (levels 1 to 3, and a Huffman-only level) in independent blocks that compress in parallel: fast, but larger files than zlib's; .NET's `ZLibStream` inflates the output. PNG uses them by default |
| `Lz4FrameCompressorGpu`, `Lz4FrameDecompressorGpu` | The LZ4 frame format. The compressor writes the same bytes as liblz4 1.10.0 at every level, with every block size, linked or not (see below); the decoder reads every liblz4 configuration and throws `Lz4FormatException` with the reason on damaged frames |
| `SnappyCompressorGpu`, `SnappyDecompressorGpu` | Snappy, raw and framed (`SnappyFormat`). The compressor is byte-identical with the Rust snap crate; damaged streams throw `SnappyFormatException` |
| `GDeflateCompressorGpu`, `GDeflateDecompressorGpu` | GDeflate (DirectStorage tile streams). The compressor writes the same bytes as Microsoft's reference at every level (see below); damaged streams throw `GDeflateFormatException` |
| `ShuffleFilterGpu` | Byte shuffle and bitshuffle, both directions (`ShuffleAsync`, `UnshuffleAsync`, `BitShuffleAsync`, `BitUnshuffleAsync`); identical with c-blosc / numcodecs and the bitshuffle library |
| `WeightPackGpu` | Lossless packing of model weight tensors (Huffman-coded chunks that .NET's `DeflateStream` inflates) |
| `Crc32Gpu`, `Xxh32Gpu` | CRC-32 (PNG) and xxHash32 (LZ4 frames) helpers |

### zlib's compressor

`DeflateEncoderGpu.EncodeAsync(data, options)` writes what zlib 1.3.1 writes when it gets all the data at once.

| `DeflateEncodeOptions` | Default | |
|---|---|---|
| `Level` | 6 | 0 (stored), 1 (fastest for a CPU) to 9 (smallest) |
| `Strategy` | `Default` | `Filtered` (small, somewhat random values, such as filtered pictures), `HuffmanOnly`, `Rle` (runs of one byte only), `Fixed` (the format's own codes) |
| `Container` | `Zlib` | `GZip`, `Raw` (as in ZIP files) |
| `WindowBits` | 15 | 8 to 15: how far back matches reach |
| `MemoryLevel` | 8 | 1 to 9: size of the hash table and of the blocks |
| `Dictionary` | null | data the reader has as well (`deflateSetDictionary`) |
| `SearchLimits` | null | own limits of the search instead of the level's (`deflateTune`) |
| `Header` | null | the fields of a gzip header: name, time, comment, extra fields, checksum |

A match depends on where the ones before it ended, so zlib is serial by nature. At levels 4 to 9 the accelerator finds the matches of every position at once, and then works out in parallel
which of them zlib takes. At levels 1 to 3 zlib does not remember every position, and which ones depends on its own choices: there each 32 KB have a thread that does what zlib does, and does it again when it
turns out that the 32 KB before it leave something else than it began with. That settles after a few runs. **Levels 4 to 9 give smaller files, and may well be as fast here.**

`DeflateDecoderGpu.DecodeAsync(data, options)` tells zlib and gzip apart by the first bytes; raw data need `Container = Raw`. `MaxOutputBytes` limits what a small file may become.
`ReadGZipHeader` returns the header's fields.

### LZ4's levels

`Lz4FrameCompressorGpu.CompressAsync(data, options)` writes what `LZ4F_compressFrame` of liblz4 1.10.0 writes with the same settings.

| `Lz4FrameOptions` | Default | |
|---|---|---|
| `Level` | 0 | 0 and 1: fast; 2: a little denser; 3 to 9: longer and longer searches; 10 to 12: the smallest files |
| `Acceleration` | 1 | levels 0 and 1: larger numbers look at fewer positions (liblz4's negative levels: level -n is `n + 1`) |
| `MaxBlockSize` | 64 KB | 64 KB, 256 KB, 1 MB or 4 MB |
| `LinkedBlocks` | false | blocks may refer to the 64 KB before them: smaller files, but they have to be read one after the other. liblz4's own default is true |
| `FavorDecompressionSpeed` | false | levels 10 to 12: slightly larger files that are read faster |
| `StoreContentSize`, `BlockChecksum`, `ContentChecksum` | true, false, false | the frame's optional fields |
| `Dictionary` | none | data the blocks may refer to (the last 64 KB count), for many small inputs that have much in common; with linked blocks only the first one uses it |
| `DictionaryId` | 0 | a number for the dictionary that goes into the frame's header; 0: none |

`CompressBlockAsync(data, options)` writes one block without a frame, of up to 1 GB, as `LZ4_compress_fast` and `LZ4_compress_HC` do (`Lz4BlockOptions`: `Level`, `Acceleration`,
`FavorDecompressionSpeed`, `Dictionary`). Such a block says neither how long it is nor how much it holds, so the reader has to know both.

`Lz4FrameDecompressorGpu` reads all of that: dictionaries with `Lz4DecodeOptions.Dictionary` (`ReadFrameInfo` gives the number of the one a frame needs), and blocks without a frame with
`DecompressBlockAsync`. What the compressor needs of a dictionary is made once and kept until a call has another one.

**Blocks of 64 KB of their own suit an accelerator best**: at the fast levels each has a thread, and `Lz4FrameDecompressorGpu` reads them side by side. With larger or linked blocks the
fast levels (and level 2) are found in rounds, as the table a position is looked up in depends on everything before it in the block. So are those of blocks without a frame. At levels 3 to 12 the size of the blocks matters less: these are cut
into pieces that are worked on side by side, and corrected where they meet.

### GDeflate's levels

`GDeflateCompressorGpu.CompressAsync(data, level)` writes what Microsoft's reference (the GDeflate library of DirectStorage) writes. The input is cut into tiles of 64 KB that are
compressed and read side by side.

| `level` | |
|---|---|
| `HuffmanOnly` (-1) | Codes for the bytes, no matches: not in the reference, and by far the fastest. For data without repeats, such as the weights of a neural network |
| `Stored` (0) | Not compressed |
| 1 to 4 | Takes the longest match at each position |
| 5 to 7 | Looks first whether the next position has a longer one. 6 is the default |
| 8 to 12 | Finds all matches, and looks for the cheapest of all ways through the data: the smallest files, and the most work and memory (2.5 MB a tile that is in work) |

The constructor's `wave` is the number of tiles in work at once.

## Limits and open work

- Browser lanes: see [status.md](status.md). Lossless WebP encode and GIF are correct on WebGPU but slow there (many
  short launches with host waits); that is being reduced.
- Not implemented: hierarchical JPEG and lossless JPEG with arithmetic coding (libjpeg-turbo has neither), HEIC (patent-encumbered, out of scope).

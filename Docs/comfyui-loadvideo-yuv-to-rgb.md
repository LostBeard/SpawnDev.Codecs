# ComfyUI LoadVideo: YUV -> RGB, derived as a black box

The first part is 4:2:0 with 8 bits, BT.601 and the limited range, against ComfyUI itself. "Every other format" below carries the rule to
the other chroma formats, bit depths, matrices and the full range. `YuvToRgbGpu` implements all of it.

ComfyUI (GPL-3) and FFmpeg (LGPL) were not read. Everything here was measured (2026-11-11) by running programs and
comparing their outputs:

1. Lore ran ComfyUI's `LoadVideo -> GetVideoComponents` on three VP9 WebMs written by ComfyUI and dumped the IMAGE
   tensors (`D:\users\tj\Projects\_DevComms\codecs-load-refs`).
2. Every value is an exact multiple of 1/65535 (16-bit RGB), and all 108 frames are bit-identical to
   `ffmpeg -sws_flags bilinear -pix_fmt gbrp16le` on the same files. A raw yuv420p input gives the same output as the
   WebM, so the ffmpeg command line tool served as the oracle for synthetic probes.
3. Probes: flat chroma (matrix and luma), chroma columns / rows alternating 68 / 188 (exact per-column weights,
   16384ths horizontally, 4096ths vertically, for 20 widths and 18 heights), impulse responses, and random images.

## The conversion

Inputs: Y (W x H), U and V (cw x ch, cw = (W + 1) / 2, ch = (H + 1) / 2), 8-bit. Output: R, G, B 16-bit.

**Chroma taps, per axis** (chroma size n, output size N, output index o; K = 16384 horizontally, 4096 vertically):

```
inc = ((n << 16) + (N >> 1)) / N                 // 16.16, rounded
xp  = o * inc + ((inc - 1) >> 1) - 32768         // centred siting; arithmetic shifts
if n < 4:  tap = clamp((xp + 32768) >> 16, 0, n - 1), weight K   (nearest)
else if xp < 0: tap 0, weight K
else:
    i = xp >> 16, f = xp & 0xFFFF
    if f >= 65405: i += 1, r = 0                 // positions just below an integer snap to it
    else: r = (f * K + 32768) >> 16
    if i >= n - 1: tap n - 1, weight K
    else: taps (i, K - r), (i + 1, r)
```

**Chroma value at 9 fraction bits** (horizontal first, truncated to 11 fraction bits, then vertical):

```
h(row)  = (wl * C[row][cl] + wr * C[row][cr]) >> 3          // 14-bit weights
c9      = (wt * h(rowT) + wb * h(rowB)) >> 14                // 12-bit weights; c9 = chroma * 512
```

**RGB** (BT.601 limited range, 8.8-ish scale; clip to [0, 65535]):

```
yt = (Y - 16) * 9539 * 512 + 8192
R = clip((yt + (c9v - 65536) * 13075) >> 14)
G = clip((yt - (c9u - 65536) * 3209 - (c9v - 65536) * 6660) >> 14)
B = clip((yt + (c9u - 65536) * 16525) >> 14)
```

**Float** (ComfyUI's IMAGE): `R * (1f / 65535f)` in float32 (a multiply by the float32 reciprocal; plain division
differs on about 0.6% of values).

Validated (a Python model of exactly this) with zero mismatches against the oracle on 150+ random image sizes from
1x1 to 1920x8 and 8x1080, odd and even, including the n < 4 cases. The accelerator kernel's tests compare against the
108 ComfyUI reference frames directly.

## Every other format

Measured 2026-12-23 against ffmpeg 8.1 (`-vf scale=flags=bilinear,format=gbrp16le`; ComfyUI's PyAV has the same libswscale 9.5.102) with
random samples over the whole range, at seven sizes for each of 4:2:0, 4:2:2, 4:4:0 and 4:4:4, 8, 10 and 12 bits, BT.601, BT.709, SMPTE
240M, BT.2020 and FCC, limited and full range: no value differs. ComfyUI's own 10-bit file (24 frames, BT.709) agrees too.

**Chroma formats.** The taps are the same rule for each axis. An axis with as many chroma as luma samples has inc = 65536, which puts
every position just below an integer: each pixel gets its own sample, whole.

**Bit depths.** Everything is brought to the scale of 8 bits as early as possible, and is the same from there on (d = bits a sample):

```
h(row)  = (wl * C[row][cl] + wr * C[row][cr]) >> (d - 5)     // 19 bits at every depth
c17     = (wt * h(rowT) + wb * h(rowB)) >> 14                // 17 bits: 65536 = no colour
yt      = (Y - black) * scale * 2^(17 - d) + 8192            // black = 16 * 2^(d - 8), scale = 9539; full range: 0 and 8192
R       = clip((yt + (c17v - 65536) * rv) >> 14)             // G, B alike
```

Until 1.1.20 the 10-bit path kept two more fraction bits to the end. That gives the same values for pictures whose width and height are even
(ComfyUI's own file is one), but with an odd width or height about a fifth of them were off by 1 or 2 of 65535.

**Matrices.** With kr and kb the weights of red and blue in luma and kg = 1 - kr - kb:

```
f       = round(factor * 255 / 224 * 65536)                  // factor: 2(1 - kr), 2 kb (1 - kb) / kg, 2 kr (1 - kr) / kg, 2(1 - kb)
f       = f * 224 / 255, cut off                             // full range only
rv, bu  = (f + 4) >> 3;   gu, gv = (4 - f) >> 3
```

**Which matrix.** For VP9 and AV1 the one the frame or sequence header names, never the container's: ffmpeg converts a VP9 file whose
header says BT.601 and whose WebM or MP4 says BT.709 by BT.601. A header that names none means BT.601. (The transfer characteristics are the
other way round: VP9's headers have none, and ffprobe shows the container's.)

**Where we do something else.** Both are swscale's own shortcuts, not colour rules:

- Planes of G, B and R (matrix 0): swscale takes them through YUV and back, which costs up to 1/255 (white, 255, becomes 65283 of 65535).
  `YuvToRgbGpu` gives each value over the largest, `value * (1f / 255f)` for 8 bits; saved again as `x * 255` without its fraction, as ComfyUI
  saves a picture, every one of the 256 bytes comes back. (`value * 257 * (1f / 65535f)` would lose one step at 1, 2, 4, 8, 16, 32, 64 and 128.)
- Pictures without chroma (AV1 monochrome): swscale takes any grey picture as full range, so black comes out as 16/255. We keep the range the
  stream names.

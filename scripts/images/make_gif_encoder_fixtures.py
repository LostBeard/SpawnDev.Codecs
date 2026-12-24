#!/usr/bin/env python3
"""
Generates the GIF ENCODER test fixtures in SpawnDev.Codecs.Demo.Shared/TestData/GifEnc/ :

  <name>.src.rgba8       the source frames, RGBA8, back to back (frame k at k * W * H * 4)
  <name>.expected.gif    the file GifEncoderGpu must produce, BYTE FOR BYTE
  <name>.canvas.rgba8    what every decoder must show for each frame of that file (palette colour, alpha 255; transparent
                         index -> 0, 0, 0, 0); checked against Pillow's decode of expected.gif at generation time
  <name>.json            width, height, frames and the encoder options (maxColors, dither, alphaThreshold, loop, delaysMs, fullFrames, interlaced)

This script is an INDEPENDENT implementation (plain Python / numpy) of the algorithms documented in
SpawnDev.Codecs/Images/Gif/GifEncoderKernels.cs (the palette search: color_quantizer.py, for Images/ColorQuantizerGpu.cs):
  * exact palette: the sorted set of opaque 0xRRGGBB colours of all frames when it fits maxColors (minus one index
    reserved for transparency when any pixel is transparent);
  * otherwise per frame: exact if it fits, else color_quantizer.search (k-means; entries sorted ascending);
  * nearest colour by squared RGB distance (lowest index on a tie), optional 8x8 Bayer ordered dither (of the strength that the
    search returns) or
    Floyd-Steinberg (pull form, weights 7/3/5/1, (sum + 8) >> 4);
  * frames after the first (unless fullFrames, or the disposals are given) are the smallest rectangle that makes the next picture out of the one before; it is
    cleared afterwards when the frame after it has transparent pixels where this one has colours. A pixel that has not changed may be transparent: a frame
    with an exact palette is coded with and without, and the shorter one is taken; a quantized one has them transparent if they are at least an
    eighth of the rectangle, and its palette is for the others;
  * LZW in segments of 32768 pixels (clear code between segments, end code after the last), min code size
    max(2, log2(table size)), 255 byte sub-blocks, table sizes padded with zeros, GCE on every frame of an animation or
    when anything is transparent (transparent index = number of colours), NETSCAPE2.0 loop extension for animations.
Every expected.gif is also opened with Pillow and each frame compared with the canvas: a file the oracle cannot read, or
reads differently, aborts the run. Files with partial or interlaced frames are read by ffmpeg as well.

Run:   python -P scripts/images/make_gif_encoder_fixtures.py        (needs numpy + pillow; numba makes the search faster)
"""
import io
import json
import math
import os
import struct
import subprocess
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import color_quantizer
OUT = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "GifEnc")
PHOTO = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "bbb_first_frame_visual.png")
os.makedirs(OUT, exist_ok=True)

SEG_PIXELS = 1 << 15


# ---------------------------------------------------------------- LZW (segmented)

def lzw_codes(idx, mcs):
    """(code, width) pairs of the whole LZW stream of the index sequence, segmented like the encoder kernel."""
    clear = 1 << mcs
    eoi = clear + 1
    out = []
    n = len(idx)
    segs = (n + SEG_PIXELS - 1) // SEG_PIXELS
    for s in range(segs):
        seq = [int(v) for v in idx[s * SEG_PIXELS:(s + 1) * SEG_PIXELS]]
        table = {}
        nxt = eoi + 1
        width = mcs + 1
        if s == 0:
            out.append((clear, width))
        prefix = seq[0]
        for k in seq[1:]:
            key = (prefix, k)
            c = table.get(key)
            if c is not None:
                prefix = c
                continue
            out.append((prefix, width))
            table[key] = nxt
            nxt += 1
            if nxt > (1 << width) and width < 12:
                width += 1
            if nxt == 4096:
                out.append((clear, width))
                table = {}
                nxt = eoi + 1
                width = mcs + 1
            prefix = k
        out.append((prefix, width))
        if nxt < 4096:
            nxt += 1
            if nxt > (1 << width) and width < 12:
                width += 1
        out.append((eoi if s == segs - 1 else clear, width))
    return out


def pack_codes(codes):
    acc = 0
    n = 0
    out = bytearray()
    for c, wd in codes:
        acc |= c << n
        n += wd
        while n >= 8:
            out.append(acc & 255)
            acc >>= 8
            n -= 8
    if n:
        out.append(acc & 255)
    return bytes(out)


def sub_blocks(data):
    out = bytearray()
    for i in range(0, len(data), 255):
        chunk = data[i:i + 255]
        out.append(len(chunk))
        out += chunk
    out.append(0)
    return bytes(out)


# ---------------------------------------------------------------- palette

def pack_rgb(c):
    return (c[0] << 16) | (c[1] << 8) | c[2]


def exact_palette(frames_rgba, thr):
    cols = set()
    for fr in frames_rgba:
        px = fr.reshape(-1, 4)
        op = px[px[:, 3] >= thr]
        for r, g, b in {(int(r), int(g), int(b)) for r, g, b in op[:, :3]}:
            cols.add((r, g, b))
    return sorted(cols, key=pack_rgb)


# ---------------------------------------------------------------- mapping

def bayer_recursive(n):
    m = np.array([[0, 2], [3, 1]])
    while m.shape[0] < n:
        m = np.block([[4 * m, 4 * m + 2], [4 * m + 3, 4 * m + 1]])
    return m


BAYER = bayer_recursive(8)


def bayer8(x, y):
    xv, yv = x & 7, y & 7
    xy = xv ^ yv
    return ((xy & 1) << 5) | ((yv & 1) << 4) | ((xy & 2) << 2) | ((yv & 2) << 1) | ((xy & 4) >> 1) | ((yv & 4) >> 2)


for _y in range(8):
    for _x in range(8):
        assert bayer8(_x, _y) == BAYER[_y, _x], "Bayer formula mismatch"


def nearest(pal_arr, r, g, b):
    d = (pal_arr[:, 0] - r) ** 2 + (pal_arr[:, 1] - g) ** 2 + (pal_arr[:, 2] - b) ** 2
    return int(np.argmin(d))      # first minimum = lowest index


def map_frame(frame, palette, exact, trans_idx, thr, dither, strength, x0=0, y0=0):
    h, w, _ = frame.shape
    idx = np.zeros((h, w), dtype=np.int64)
    pal_arr = np.array(palette, dtype=np.int64).reshape(-1, 3)
    lookup = {pack_rgb(c): i for i, c in enumerate(palette)}
    err = np.zeros((h, w, 3), dtype=np.int64)
    for y in range(h):
        for x in range(w):
            r, g, b, a = (int(v) for v in frame[y, x])
            if a < thr:
                idx[y, x] = trans_idx
                continue
            if exact:
                idx[y, x] = lookup[pack_rgb((r, g, b))]
                continue
            if dither == 1:
                t = ((2 * bayer8(x0 + x, y0 + y) - 63) * strength + 512) >> 10
                r, g, b = (min(255, max(0, v + t)) for v in (r, g, b))
            elif dither == 2:
                acc = np.zeros(3, dtype=np.int64)
                if x > 0:
                    acc += 7 * err[y, x - 1]
                if y > 0:
                    if x + 1 < w:
                        acc += 3 * err[y - 1, x + 1]
                    acc += 5 * err[y - 1, x]
                    if x > 0:
                        acc += err[y - 1, x - 1]
                r, g, b = (min(255, max(0, v + ((int(s) + 8) >> 4))) for v, s in zip((r, g, b), acc))
            i = nearest(pal_arr, r, g, b)
            idx[y, x] = i
            if dither == 2:
                err[y, x] = (r - palette[i][0], g - palette[i][1], b - palette[i][2])
    return idx


# ---------------------------------------------------------------- the encoder (reference)

def table_for(entries):
    size = 2
    while size < entries:
        size <<= 1
    return size


def box_of(mask):
    """(x0, y0, x1, y1) around what is set, or None."""
    ys, xs = np.nonzero(mask)
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1) if len(xs) else None


def union(a, b):
    if a is None or b is None:
        return a or b
    return min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])


def overlap(a, b):
    if a is None or b is None:
        return None
    c = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return c if c[0] < c[2] and c[1] < c[3] else None


def same(a, b, thr):
    """Pixels that are opaque in both pictures and have the same colour."""
    return (a[..., 3] >= thr) & (b[..., 3] >= thr) & (a[..., :3] == b[..., :3]).all(axis=2)


def plan(frames, thr):
    """Per frame: rectangle, disposal, whether unchanged pixels may be transparent, how many pixels have changed."""
    h, w = frames[0].shape[:2]
    out = [[(0, 0, w, h), 1, False, 0]]
    for f in range(1, len(frames)):
        was, now = (frames[k][..., 3] >= thr for k in (f - 1, f))
        changed = now & ~same(frames[f - 1], frames[f], thr)
        cleared = box_of(was & ~now)
        if cleared:
            out[-1][0] = union(out[-1][0], cleared)
            out[-1][1] = 2
        box = box_of(changed)
        if cleared:
            box = union(box, overlap(box_of(now), out[-1][0]))
        out.append([box, 1, not cleared, int(changed.sum())])
    for part in out:
        part[0] = part[0] or (0, 0, 1, 1)
        part[2] = part[2] and part[3] < (part[0][2] - part[0][0]) * (part[0][3] - part[0][1])
    return out


def interlaced_rows(h):
    return [*range(0, h, 8), *range(4, h, 8), *range(2, h, 4), *range(1, h, 2)]


def encode_reference(frames, opts):
    """frames: list of (H,W,4) uint8. Returns (gif bytes, canvases list of (H,W,4) uint8)."""
    F = len(frames)
    h, w, _ = frames[0].shape
    thr = opts["alphaThreshold"]
    maxc = opts["maxColors"]
    anim_trans = any(bool((f[..., 3] < thr).any()) for f in frames)
    limit = maxc - (1 if anim_trans else 0)
    glob = exact_palette(frames, thr)
    global_exact = len(glob) <= limit
    disp = [-1] * F if opts.get("disposals") is None else opts["disposals"]
    if F == 1 or opts["fullFrames"] or opts.get("disposals") is not None:
        parts = [[(0, 0, w, h), d if d >= 0 else 0 if F == 1 else 2 if anim_trans else 1, False, 0] for d in disp]
    else:
        parts = plan(frames, thr)
    want = any(p[2] for p in parts)

    def cut(k, blank):
        """The rectangle of frame k, without its unchanged pixels if blank."""
        x0, y0, x1, y1 = parts[k][0]
        seen = frames[k][..., 3] >= thr
        if blank:
            seen &= ~same(frames[k - 1], frames[k], thr)
        out = frames[k].copy()
        out[..., 3] = np.where(seen, 255, 0)
        return out[y0:y1, x0:x1]

    # per frame: palette, exact, strength, transparent index (-1: none), the ways to code it (False: all colours, True: unchanged pixels transparent)
    infos = []
    for k in range(F):
        box, _, blanks, changed = parts[k]
        area = (box[2] - box[0]) * (box[3] - box[1])
        whole = cut(k, False)
        if global_exact:
            trans = len(glob) if anim_trans or (want and len(glob) < maxc) else -1
            infos.append((glob, True, 0, trans, [False, True] if blanks and trans >= 0 else [False]))
            continue
        own = exact_palette([whole], 128)
        if len(own) <= limit:
            trans = len(own) if anim_trans or (blanks and len(own) < maxc) else -1
            infos.append((own, True, 0, trans, [False, True] if blanks and trans >= 0 else [False]))
            continue
        if blanks:
            own = exact_palette([cut(k, True)], 128)
            if len(own) < maxc:
                infos.append((own, True, 0, len(own), [True]))
                continue
        blank = blanks and (area - changed) * 8 >= area and maxc >= 16
        found, strength = color_quantizer.search([cut(k, blank)], maxc - 1 if blank else limit, 128)
        palette = [tuple(int(v) for v in c[:3]) for c in found]
        infos.append((palette, False, strength, len(palette) if anim_trans or blank else -1, [blank]))

    single = global_exact or F == 1
    gce = F > 1 or anim_trans
    loop_ext = F > 1 and opts["loop"] >= 0
    delays = opts.get("delaysMs") or [opts["frameDelayMs"]] * F
    out = bytearray(b"GIF89a")
    tables = []
    for p, _, _, trans, _ in infos:
        size = table_for(len(p) + (1 if trans >= 0 else 0))
        tables.append((size, b"".join(bytes(p[i]) if i < len(p) else bytes(3) for i in range(size))))
    if single:
        size, tab = tables[0]
        out += struct.pack("<HHBBB", w, h, 0x80 | (7 << 4) | (int(math.log2(size)) - 1), 0, 0) + tab
    else:
        out += struct.pack("<HHBBB", w, h, 0, 0, 0)
    if loop_ext:
        out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01" + struct.pack("<H", opts["loop"]) + b"\x00"
    canvases = []
    canvas = np.zeros((h, w, 4), dtype=np.uint8)
    chosen = []
    for k in range(F):
        pal, exact, strength, trans, ways = infos[k]
        (x0, y0, x1, y1), disposal, _, _ = parts[k]
        size, tab = tables[k]
        mcs = max(2, int(math.log2(size)))
        best = None
        for blank in ways:
            idx = map_frame(cut(k, blank), pal, exact, trans, 128, opts["dither"], strength, x0, y0)
            rows = idx[interlaced_rows(y1 - y0)] if opts["interlaced"] else idx
            data = pack_codes(lzw_codes(rows.reshape(-1), mcs))
            if best is None or len(data) <= len(best[1]):
                best = idx, data, blank
        idx, data, blank = best
        chosen.append((x1 - x0, y1 - y0, "blank" if blank else "full"))
        if gce:
            cs = min(65535, (delays[k] + 5) // 10)
            out += b"\x21\xf9\x04" + bytes([(disposal << 2) | (1 if trans >= 0 else 0)]) + struct.pack("<H", cs) + bytes([max(trans, 0)]) + b"\x00"
        local = 0 if single else 0x80 | (int(math.log2(size)) - 1)
        out += b"\x2c" + struct.pack("<HHHHB", x0, y0, x1 - x0, y1 - y0, local | (0x40 if opts["interlaced"] else 0))
        if local:
            out += tab
        out += bytes([mcs]) + sub_blocks(data)

        before = canvas.copy()
        lut = np.array([(*c, 255) for c in pal] + [(0, 0, 0, 0)], dtype=np.uint8)
        drawn = idx != trans
        canvas[y0:y1, x0:x1][drawn] = lut[idx[drawn]]
        canvases.append(canvas.copy())
        if disposal == 2:
            canvas[y0:y1, x0:x1] = 0
        elif disposal == 3:
            canvas = before
    out += b"\x3b"
    return bytes(out), canvases, dict(exacts=[i[1] for i in infos], limit=limit, chosen=chosen, full=[p[0] == (0, 0, w, h) for p in parts])


# ---------------------------------------------------------------- fixtures

def save(name, frames, **kw):
    opts = dict(maxColors=256, dither=0, alphaThreshold=128, loop=0, frameDelayMs=100, delaysMs=None, disposals=None, fullFrames=False, interlaced=False)
    opts.update(kw)
    h, w, _ = frames[0].shape
    gif, canvases, info = encode_reference(frames, opts)
    # the oracle must read the expected file exactly the way the canvases say
    im = Image.open(io.BytesIO(gif))
    assert im.n_frames == len(frames), f"{name}: Pillow sees {im.n_frames} frames"
    for k in range(len(frames)):
        im.seek(k)
        got = np.asarray(im.convert("RGBA"), dtype=np.uint8)
        if not np.array_equal(got, canvases[k]):
            bad = np.argwhere((got != canvases[k]).any(axis=2))
            raise SystemExit(f"{name}: Pillow disagrees with the reference canvas on frame {k} at {bad[0]}: "
                             f"{got[tuple(bad[0])]} vs {canvases[k][tuple(bad[0])]}")
    if opts["interlaced"] or not all(info["full"]):
        run = subprocess.run(["ffmpeg", "-v", "error", "-f", "gif", "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", "rgba", "-"], input=gif, capture_output=True)
        seen = np.frombuffer(run.stdout, np.uint8).reshape(-1, h, w, 4)
        assert len(seen) == len(frames), (name, len(seen), run.stderr)
        for k, canvas in enumerate(canvases):
            shown = canvas[..., 3] > 0
            assert (seen[k][..., 3] == canvas[..., 3]).all() and (seen[k][shown] == canvas[shown]).all(), f"{name}: ffmpeg disagrees on frame {k}"
    with open(os.path.join(OUT, name + ".src.rgba8"), "wb") as fp:
        fp.write(b"".join(f.tobytes() for f in frames))
    with open(os.path.join(OUT, name + ".expected.gif"), "wb") as fp:
        fp.write(gif)
    with open(os.path.join(OUT, name + ".canvas.rgba8"), "wb") as fp:
        fp.write(b"".join(c.tobytes() for c in canvases))
    extra = {}
    if len(frames) == 1 and opts["dither"] == 0 and not info["exacts"][0]:
        # Pillow's own quantizers on the same picture and colour budget, measured the way the test measures ours:
        # PSNR over the three colour channels of the opaque pixels.
        f = frames[0]
        opaque = f[..., 3] >= opts["alphaThreshold"]
        src_rgb = f[..., :3].astype(np.float64)

        def psnr(mapped):
            diff = (mapped.astype(np.float64) - src_rgb)[opaque]
            mse = (diff ** 2).sum() / (3 * diff.shape[0] // 3 * 3 / 3) if diff.size else 0.0
            n = diff.shape[0]
            sq = float((diff ** 2).sum())
            return 99.0 if sq == 0 else 10 * math.log10(255.0 * 255.0 * 3 * n / sq)

        base = Image.fromarray(f[..., :3])
        k = info["limit"]
        mc = base.quantize(colors=k, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE).convert("RGB")
        oc = base.quantize(colors=k, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE).convert("RGB")
        ours = canvases[0][..., :3]
        extra = dict(pillowMedianCutPsnr=psnr(np.asarray(mc)), pillowOctreePsnr=psnr(np.asarray(oc)), oursPsnr=psnr(ours))
    with open(os.path.join(OUT, name + ".json"), "w") as fp:
        json.dump(dict(width=w, height=h, frames=len(frames), **opts, **extra), fp)
    note = "" if not extra else "  PSNR ours %.2f dB, Pillow median cut %.2f dB, octree %.2f dB" % (extra["oursPsnr"], extra["pillowMedianCutPsnr"], extra["pillowOctreePsnr"])
    if not all(info["full"]):
        note = f"  full frames {len(encode_reference(frames, {**opts, 'fullFrames': True})[0])}; " + " ".join(f"{a}x{b}{'-' if c == 'blank' else ''}" for a, b, c in info["chosen"][1:12])
    print(f"{name}: {w}x{h} x{len(frames)}  {len(gif)} bytes  (Pillow agrees){note}")


def rgba(rgb, alpha=255):
    a = np.full(rgb.shape[:2] + (1,), alpha, dtype=np.uint8) if np.isscalar(alpha) else alpha[..., None].astype(np.uint8)
    return np.concatenate([rgb.astype(np.uint8), a], axis=2)


def main():
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    rng = np.random.default_rng(0x47494645)

    def random_colours(n):
        return rng.integers(0, 256, size=(n, 3))

    # ---- exact palettes, single picture --------------------------------------------------------------
    save("exact_1x1", [rgba(np.array([[[12, 200, 77]]]))])
    save("exact_two_colours_5x3", [rgba(random_colours(2)[rng.integers(0, 2, size=(3, 5))])])
    pal = random_colours(40)
    save("exact_40_colours_31x17", [rgba(pal[rng.integers(0, 40, size=(17, 31))])])
    pal = np.array([[i, (i * 7) % 256, (i * 13) % 256] for i in range(256)])
    pix = pal[(np.arange(40 * 40) % 256)].reshape(40, 40, 3)
    save("exact_256_colours", [rgba(pix)])
    pal = random_colours(255)
    a = np.where(rng.random((32, 48)) < 0.2, 0, 255)
    pix = pal[rng.integers(0, 255, size=(32, 48))]
    pix[0, :255 % 48] = 0
    k = 0
    for y in range(32):
        for x in range(48):
            if k < 255 and a[y, x] == 255:
                pix[y, x] = pal[k]
                k += 1
    save("exact_255_colours_plus_transparent", [rgba(pix, a)])
    save("exact_all_transparent_6x6", [rgba(np.zeros((6, 6, 3)), 0)])
    pal = random_colours(9)
    a = rng.integers(0, 256, size=(11, 13))
    save("exact_alpha_threshold_boundary", [rgba(pal[rng.integers(0, 9, size=(11, 13))], a)], alphaThreshold=100)
    save("exact_alpha_threshold_0", [rgba(pal[rng.integers(0, 9, size=(11, 13))], a)], alphaThreshold=0)
    pal = random_colours(100)
    save("exact_single_row_300x1", [rgba(pal[rng.integers(0, 100, size=(1, 300))])])
    save("exact_single_column_1x300", [rgba(pal[rng.integers(0, 100, size=(300, 1))])])

    # ---- LZW stress: tables that fill and clear, and several segments -----------------------------------
    pal = random_colours(256)
    save("exact_noise_256_100x100", [rgba(pal[rng.integers(0, 256, size=(100, 100))])])
    yy, xx = np.mgrid[0:120, 0:300]
    smooth = np.stack([(xx // 3) % 40 * 6, (yy // 2) % 40 * 6, ((xx + yy) // 5) % 6 * 40], axis=2)
    save("quant_smooth_300x120_multi_segment", [rgba(smooth)])
    pal = random_colours(256)
    noise = pal[rng.integers(0, 256, size=(300, 400))]
    save("exact_multi_segment_noise_400x300", [rgba(noise)])
    save("exact_runs_90x90", [rgba(np.zeros((90, 90, 3), dtype=np.int64) + (np.arange(90) // 7 % 2 * 200)[:, None, None])])

    # ---- exact animations (one shared palette) -----------------------------------------------------------
    pal = random_colours(60)
    frames = []
    for k in range(8):
        pix = pal[rng.integers(0, 60, size=(16, 24))]
        a = np.where(rng.random((16, 24)) < 0.25, 0, 255)
        frames.append(rgba(pix, a))
    save("anim_exact_transparent_8x", frames, fullFrames=True, delaysMs=[10 * (k + 1) for k in range(8)], loop=0)
    frames = [rgba(pal[rng.integers(0, 60, size=(10, 12))]) for _ in range(5)]
    save("anim_exact_opaque_5x", frames, fullFrames=True, loop=3, frameDelayMs=70)
    save("anim_exact_no_loop_extension", frames[:3], fullFrames=True, loop=-1)
    save("anim_exact_explicit_disposals", frames[:3], disposals=[1, 2, 3])
    frames = [rgba(pal[rng.integers(0, 60, size=(9, 9))], np.where(rng.random((9, 9)) < 0.3, 0, 255)) for _ in range(70)]
    save("anim_exact_70_frames", frames, fullFrames=True, frameDelayMs=40)

    # ---- quantized pictures --------------------------------------------------------------------------------
    photo = np.asarray(Image.open(PHOTO).convert("RGB"), dtype=np.uint8)
    small = np.asarray(Image.fromarray(photo).resize((160, 90), Image.Resampling.BOX), dtype=np.uint8)
    for dither, nm in ((0, "none"), (1, "ordered"), (2, "floyd")):
        save(f"quant_photo_160x90_256_{nm}", [rgba(small)], dither=dither)
    for k, dither in ((64, 0), (16, 1), (16, 2), (2, 0), (3, 2)):
        save(f"quant_photo_160x90_max{k}_d{dither}", [rgba(small)], maxColors=k, dither=dither)
    save("quant_photo_320x180_256_none_multi_segment", [rgba(photo)])
    save("quant_photo_320x180_64_floyd_multi_segment", [rgba(photo)], maxColors=64, dither=2)
    # transparency + quantization: the transparent index is reserved
    holes = np.zeros((90, 160), dtype=np.int64)
    holes[(((xx[:90, :160] // 12) + (yy[:90, :160] // 9)) % 5) == 0] = 1
    a = np.where(holes == 1, 0, 255)
    for dither in (0, 1, 2):
        save(f"quant_photo_transparent_d{dither}", [rgba(small, a)], dither=dither)
    save("quant_photo_transparent_max8", [rgba(small, a)], maxColors=8)
    save("quant_photo_transparent_max2", [rgba(small, a)], maxColors=2)
    save("quant_photo_transparent_max3_floyd", [rgba(small, a)], maxColors=3, dither=2)

    # ---- quantized animations: per-frame local palettes -----------------------------------------------------
    frames = []
    for k in range(5):
        crop = photo[k * 12:k * 12 + 72, k * 20:k * 20 + 128]
        frames.append(rgba(crop))
    save("anim_quant_5x_local_palettes", frames, fullFrames=True, dither=0, frameDelayMs=80)
    save("anim_quant_5x_ordered", frames, fullFrames=True, dither=1)
    save("anim_quant_3x_floyd", frames[:3], fullFrames=True, dither=2)
    # a frame that fits exactly next to frames that do not (its own exact local palette)
    mixed = [frames[0], rgba(random_colours(30)[rng.integers(0, 30, size=(72, 128))]), frames[2]]
    save("anim_quant_mixed_exact_and_quantized", mixed, fullFrames=True, dither=1)
    tr = [rgba(f[..., :3], np.where(rng.random(f.shape[:2]) < 0.15, 0, 255)) for f in frames[:4]]
    save("anim_quant_transparent_4x", tr, fullFrames=True, dither=0, delaysMs=[50, 60, 70, 80])

    # ---- interlaced pictures: every number of rows modulo 8, one with several segments, one with error diffusion ----------
    pal = random_colours(20)
    for rows in (1, 2, 3, 4, 5, 6, 7, 8, 9, 17):
        save(f"interlaced_exact_11x{rows}", [rgba(pal[rng.integers(0, 20, size=(rows, 11))])], interlaced=True)
    save("interlaced_quant_floyd", [rgba(small)], maxColors=32, dither=2, interlaced=True)
    save("interlaced_quant_multi_segment", [rgba(photo)], interlaced=True)

    # ---- frames that are only what has changed ---------------------------------------------------------------
    def moving(back, count, size=(20, 14), colour=(200, 40, 30), alpha=None):
        """A ball that crosses the picture; with alpha on nothing."""
        hh, ww = back.shape[:2]
        yy2, xx2 = np.mgrid[0:hh, 0:ww]
        out = []
        for i in range(count):
            ball = ((xx2 - 12 - 9 * i) / size[0]) ** 2 + ((yy2 - 14 - 5 * i) / size[1]) ** 2 < 1
            rim = ball & ~(((xx2 - 12 - 9 * i) / (size[0] - 3)) ** 2 + ((yy2 - 14 - 5 * i) / (size[1] - 3)) ** 2 < 1)
            c = np.where(ball[..., None], colour, back)
            c = np.where(rim[..., None], (0, 0, 0), c)
            out.append(rgba(c) if alpha is None else rgba(np.where(ball[..., None], c, 0), np.where(ball, 255, alpha)))
        return out

    paper = np.zeros((60, 100, 3), dtype=np.int64) + 240
    paper[::6] = 200
    save("part_ball_on_paper", moving(paper, 7))
    save("part_ball_on_photo", moving(small, 5))
    save("part_ball_on_photo_ordered", moving(small, 5), dither=1)
    save("part_ball_on_photo_floyd_16", moving(small, 4), maxColors=16, dither=2)
    save("part_ball_on_photo_interlaced", moving(small, 4), interlaced=True)
    save("part_ball_on_photo_max8", moving(small, 4), maxColors=8)
    save("part_ball_on_nothing", moving(paper, 7, alpha=0))
    few = random_colours(5)[rng.integers(0, 5, size=(40, 50))]
    noise = random_colours(256)
    # nothing changes; one pixel; a corner; everything
    still = [few.copy() for _ in range(6)]
    still[2:] = [s.copy() for s in still[2:]]
    for k in range(2, 6):
        still[k][39, 49] = (1, 2, 3)
    for k in range(3, 6):
        still[k][:9, :7] = few[20:29, 30:37]
    still[5][:] = few[::-1, ::-1]
    save("part_nothing_a_pixel_a_corner_all", [rgba(s) for s in still], delaysMs=[10, 20, 30, 40, 50, 60])
    # a palette of 256 that has no room for a transparent index, and one of 255 that has
    base = noise[np.arange(64 * 40).reshape(40, 64) % 256]
    dots = [base.copy() for _ in range(3)]
    dots[1][10:14, 20:30] = noise[7]
    dots[2][10:20, 40:43] = noise[9]
    save("part_256_colours", [rgba(d) for d in dots])
    base = noise[np.arange(64 * 40).reshape(40, 64) % 255]
    dots = [base.copy() for _ in range(3)]
    dots[1][10:14, 20:30] = noise[7]
    dots[2][10:20, 40:43] = noise[9]
    save("part_255_colours", [rgba(d) for d in dots])
    # pieces that come, go and come back, with holes; half-transparent pixels on both sides of the threshold
    pieces = []
    for k in range(9):
        a = np.zeros((36, 52), dtype=np.int64)
        for j in range(4):
            if (k >> (j % 3)) + j & 1:
                a[3 + 7 * j:12 + 7 * j, 5 + 9 * j + 2 * k:18 + 9 * j + 2 * k] = 90 + 30 * j
        c = np.zeros((36, 52, 3), dtype=np.int64) + random_colours(1)[0] * 0 + np.array([40 * (k % 3), 200, 90])
        c[::3, ::2] = (250, 250, 10)
        pieces.append(rgba(c, a))
    save("part_pieces_come_and_go", pieces, alphaThreshold=125)
    save("part_pieces_come_and_go_interlaced", pieces, alphaThreshold=125, interlaced=True)
    # quantized frames with holes, and a small change in a photo whose changed pixels alone have few colours
    save("part_photo_pieces", [rgba(f.astype(np.int64)[..., :3], np.where((xx[:72, :128] // 16 + yy[:72, :128] // 12 + k // 2) % 4 == 0, 0, 255)) for k, f in enumerate(frames)])
    flash = [small.astype(np.int64), small.astype(np.int64).copy(), small.astype(np.int64).copy()]
    for k in (1, 2):
        for j in range(12):
            flash[k][5 + 6 * j, 10:150] = (255 - 20 * j, 20 * j, 128 * (k - 1))
    save("part_lines_over_photo", [rgba(f) for f in flash])
    # several segments in a rectangle, next to a small one
    big = [rgba(photo)] * 1 + [rgba(np.roll(photo, 3, axis=1))]
    third = big[1].copy()
    third[100:120, 200:260, :3] = 255 - third[100:120, 200:260, :3]
    save("part_photo_320x180", big + [third])
    print("done")


if __name__ == "__main__":
    main()

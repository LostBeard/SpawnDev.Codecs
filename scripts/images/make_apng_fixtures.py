#!/usr/bin/env python3
"""
Generates the animated PNG fixtures: SpawnDev.Codecs.Demo.Shared/TestData/Apng/<name>.png, the canvases as they look while each frame is shown
(<name>.rgba8.gz, and <name>.rgba16.gz where listed: all frames one after the other), and files.tsv: per file the size, the number of plays and per frame
"x,y,width,height,milliseconds,dispose,blend".

Truth: the sample arrays the files are made from, converted as in make_png_fixtures.py and composed by the rules of the PNG specification (third edition):
the canvas starts transparent; "source" replaces; "over" is alpha = fa + (1 - fa) ba, colour = (fc fa + bc (1 - fa) ba) / alpha in exact integers, rounded to the
nearest value; dispose none / background (clear the rectangle) / previous (restore it; for the first frame: background). The picture is composed in the output's
depth: 16-bit samples shown in 8 bits are cut to 8 before they are composed.

Checks while generating:
  - ffmpeg (its apng decoder) shows the same number of frames and the same canvases: exact, except where a translucent pixel is drawn over one that is not
    opaque or by "over" at all, where its integer arithmetic is coarser (the largest difference is printed, and must stay small;
    colours below an alpha of 0 are not compared there: drawing a transparent pixel leaves the canvas's, ffmpeg takes the frame's). It has no "over" for 16 bits;
  - Pillow agrees exactly on every file without "over" (it pastes with the alpha as the mask, which is another formula).
The files "pillow_*" are written by Pillow the way ComfyUI's SaveAnimatedPNG does.

Run:   <venv>/python scripts/images/make_apng_fixtures.py        (needs numpy + pillow, ffmpeg on the PATH)
"""
import gzip
import io
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_png_fixtures import CHANNELS, chunk, encode_image, make_samples, to_rgba

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Apng")
os.makedirs(OUT, exist_ok=True)
NONE, BACKGROUND, PREVIOUS = 0, 1, 2
SOURCE, OVER = 0, 1
table = []


def zlib_of(samples, ctype, depth, interlace):
    """The zlib stream of a picture: what encode_image puts into its IDAT chunks."""
    png = encode_image(samples, ctype, depth, interlace, [0, 1, 2, 3, 4], 1 << 30)
    p, data = 8, b""
    while p < len(png):
        n, tag = struct.unpack(">I4s", png[p:p + 8])
        if tag == b"IDAT":
            data += png[p + 8:p + 8 + n]
        p += 12 + n
    return data


def over(front, back, top):
    f, b = front.astype(object), back.astype(object)
    fa, ba = f[..., 3:], b[..., 3:]
    u = fa * top
    a = u + (top - fa) * ba
    safe = np.where(a > 0, a, 1)
    rgb = (2 * (f[..., :3] * u + b[..., :3] * (a - u)) + a) // (2 * safe)
    out = np.concatenate([rgb, (a + top // 2) // top], axis=2)
    return np.where(fa == 0, b, out).astype(np.int64)


def compose(w, h, pictures, frames, top):
    canvas = np.zeros((h, w, 4), np.int64)
    shown = []
    for k, (px, f) in enumerate(zip(pictures, frames)):
        r = (slice(f["y"], f["y"] + px.shape[0]), slice(f["x"], f["x"] + px.shape[1]))
        before = canvas.copy()
        canvas[r] = over(px, canvas[r], top) if f["blend"] == OVER else px
        shown.append(canvas.copy())
        if f["dispose"] == BACKGROUND or (f["dispose"] == PREVIOUS and k == 0):
            canvas[r] = 0
        elif f["dispose"] == PREVIOUS:
            canvas = before
    return np.stack(shown)


def ms(num, den):
    den = den or 100
    return (num * 1000 + den // 2) // den


def gz(path, data):
    with open(path, "wb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=9) as g:
            g.write(data)


def record(name, png, w, h, plays, frames, shown8, shown16=None, exact_ffmpeg=True, check_ffmpeg=True, pillow=True, default_apart=False, twin=None):
    path = os.path.join(OUT, name + ".png")
    with open(path, "wb") as f:
        f.write(png)
    gz(os.path.join(OUT, name + ".rgba8.gz"), shown8.astype(np.uint8).tobytes())
    if shown16 is not None:
        gz(os.path.join(OUT, name + ".rgba16.gz"), shown16.astype("<u2").tobytes())
    table.append("\t".join([name, str(w), str(h), str(plays), str(int(shown16 is not None)),
                            " ".join(",".join(str(v) for v in f) for f in frames)]))
    note = []
    if check_ffmpeg:
        deep = png[24] == 16   # the file's bit depth: compared as it is
        shown_file = path
        if twin:
            shown_file = os.path.join(tempfile.gettempdir(), f"apng_twin_{os.getpid()}.png")
            with open(shown_file, "wb") as f:
                f.write(twin)
        p = subprocess.run(["ffmpeg", "-hide_banner", "-v", "error", "-i", shown_file, "-f", "rawvideo", "-pix_fmt", "rgba64le" if deep else "rgba", "-fps_mode", "passthrough", "-"],
                           capture_output=True)
        if twin:
            os.remove(shown_file)
        if p.stderr:
            raise Exception(name + ": " + p.stderr.decode()[:400])
        got = np.frombuffer(p.stdout, "<u2" if deep else np.uint8).reshape(-1, h, w, 4).astype(np.int64)
        if default_apart:   # the twin's first frame is empty
            got = got[1:]
        if len(got) != len(shown8):
            raise Exception(f"{name}: ffmpeg shows {len(got)} frames, not {len(shown8)}")
        want = shown16 if deep else shown8
        difference = abs(got - want)
        if not exact_ffmpeg:   # the colours of pixels that both show as fully transparent are nobody's business
            difference[(got[..., 3] == 0) & (want[..., 3] == 0)] = 0
        largest = int(difference.max())
        if largest > (0 if exact_ffmpeg else 6):
            raise Exception(f"{name}: ffmpeg differs by {largest}")
        note.append(f"ffmpeg {largest}" + (" (twin)" if twin else ""))
    im = Image.open(path)
    if pillow and len(frames) > 0:
        skip = 1 if default_apart else 0
        if getattr(im, "n_frames", 1) != len(shown8) + skip:
            raise Exception(f"{name}: Pillow has {im.n_frames} frames")
        for k in range(len(shown8)):
            im.seek(k + skip)
            if not np.array_equal(np.asarray(im.convert("RGBA"), np.int64), shown8[k]):
                raise Exception(f"{name}: Pillow differs in frame {k}")
        note.append("Pillow")
    print(f"{name}: {len(png)} bytes, {len(shown8)} frames; " + ", ".join(note))


def build(w, h, ctype, depth, frames, plays=0, plte=None, palpha=None, key=None, default=None, interlace=False, data_chunk=1 << 30, between=b"", empty_chunks=False):
    trns = bytes(palpha) if palpha is not None else b"".join(struct.pack(">H", k) for k in key) if key is not None else None
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, depth, ctype, 0, 0, 1 if interlace else 0))
    png += chunk(b"acTL", struct.pack(">II", len(frames), plays))
    if plte is not None:
        png += chunk(b"PLTE", bytes(np.asarray(plte, np.uint8).reshape(-1)))
    if trns is not None:
        png += chunk(b"tRNS", trns)
    seq = 0
    if default is not None:
        png += chunk(b"IDAT", zlib_of(default, ctype, depth, interlace))
    for k, f in enumerate(frames):
        fh, fw = f["samples"].shape[:2]
        png += chunk(b"fcTL", struct.pack(">IIIIIHHBB", seq, fw, fh, f["x"], f["y"], f["num"], f["den"], f["dispose"], f["blend"]))
        seq += 1
        png += between
        data = zlib_of(f["samples"], ctype, depth, interlace)
        for at in range(0, len(data), data_chunk):
            if k == 0 and default is None:
                png += chunk(b"IDAT", data[at:at + data_chunk])
                if empty_chunks and at == 0:
                    png += chunk(b"IDAT", b"")
            else:
                png += chunk(b"fdAT", struct.pack(">I", seq) + data[at:at + data_chunk])
                seq += 1
                if empty_chunks and at == 0:
                    png += chunk(b"fdAT", struct.pack(">I", seq))
                    seq += 1
    return png + chunk(b"IEND", b"")


def animation(name, w, h, ctype, depth, frames, plays=0, plte=None, palpha=None, key=None, wide=False, default=None, twin=False, checks=None, **how):
    """
    frames: dicts with samples, x, y, num, den, dispose, blend. default: samples of a picture that is not a frame. twin: ffmpeg judges a file of the same pixels in
    RGBA (it composes palette pictures as palette indices, so that it cannot show a mixture). It does not read files whose default image is not a frame: for them it gets
    one in which an empty frame comes first, which leaves the same canvas. (Pillow 12 leaves the default image on the canvas where the first frame does not cover it.)
    """
    checks = checks or {}
    png = build(w, h, ctype, depth, frames, plays, plte, palpha, key, default, **how)
    both = [to_rgba(f["samples"], ctype, depth, plte, palpha, key) for f in frames]
    shown8 = compose(w, h, [b[0] for b in both], frames, 255)
    shown16 = compose(w, h, [b[1] for b in both], frames, 65535) if wide else None
    listed = [(f["x"], f["y"], f["samples"].shape[1], f["samples"].shape[0], ms(f["num"], f["den"]), f["dispose"], f["blend"]) for f in frames]
    any_over = any(f["blend"] == OVER for f in frames)
    checks.setdefault("exact_ffmpeg", not (any_over and (ctype in (4, 6) or palpha is not None)))
    checks.setdefault("pillow", not any_over)
    if twin or default is not None:
        same = [dict(f, samples=b[0]) for f, b in zip(frames, both)]
        if default is not None:
            same.insert(0, dict(samples=np.zeros((h, w, 4), np.int64), x=0, y=0, num=0, den=1, dispose=NONE, blend=SOURCE))
            checks["pillow"] = False
        checks["twin"] = build(w, h, 6, 8, same, plays)
    record(name, png, w, h, plays, listed, shown8, shown16, default_apart=default is not None, **checks)


def main():
    rng = np.random.default_rng(0x41504E47)

    def samples(w, h, ctype, depth):
        s = make_samples(rng, w, h, CHANNELS[ctype], depth)
        if ctype in (4, 6):   # some areas transparent, some opaque
            top = (1 << depth) - 1
            s[: h // 3, :, -1] = 0
            s[h // 3: h // 2, :, -1] = top
        return s

    def frame(w, h, ctype, depth, x=0, y=0, num=1, den=10, dispose=NONE, blend=SOURCE):
        return dict(samples=samples(w, h, ctype, depth), x=x, y=y, num=num, den=den, dispose=dispose, blend=blend)

    def somewhere(W, H, ctype, depth, dispose, blend, **more):
        w, h = int(rng.integers(1, W)), int(rng.integers(1, H))
        return frame(w, h, ctype, depth, int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1)), dispose=dispose, blend=blend, **more)

    # every disposal followed by every disposal, both blends
    W, H = 31, 23
    rules = [frame(W, H, 6, 8, dispose=PREVIOUS)]
    for first in (NONE, BACKGROUND, PREVIOUS):
        for second in (NONE, BACKGROUND, PREVIOUS):
            rules += [somewhere(W, H, 6, 8, first, OVER), somewhere(W, H, 6, 8, second, OVER), somewhere(W, H, 6, 8, second, SOURCE)]
    animation("rgba8_rules", W, H, 6, 8, rules, wide=True)
    animation("rgba16_rules", 21, 17, 6, 16, [frame(21, 17, 6, 16)] + [somewhere(21, 17, 6, 16, k % 3, 1 - k % 2) for k in range(9)], wide=True, checks=dict(check_ffmpeg=False))
    animation("rgba16_source", 21, 17, 6, 16, [frame(21, 17, 6, 16)] + [somewhere(21, 17, 6, 16, k % 3, SOURCE) for k in range(5)], wide=True)
    animation("rgba8_source", W, H, 6, 8, [frame(W, H, 6, 8)] + [somewhere(W, H, 6, 8, k % 3, SOURCE) for k in range(8)])
    # whole frames in between: what is before them does not show
    animation("rgba8_whole", 17, 13, 6, 8, [frame(17, 13, 6, 8, dispose=d, blend=b) if whole else somewhere(17, 13, 6, 8, d, b) for whole, d, b in (
        (1, NONE, OVER), (0, NONE, OVER), (1, PREVIOUS, SOURCE), (0, NONE, OVER), (1, NONE, SOURCE), (0, PREVIOUS, OVER), (1, BACKGROUND, SOURCE), (0, NONE, OVER),
        (1, NONE, OVER), (0, BACKGROUND, SOURCE))])
    # colour types
    animation("rgb8", W, H, 2, 8, [frame(W, H, 2, 8)] + [somewhere(W, H, 2, 8, NONE, k % 2) for k in range(5)], checks=dict(pillow=True))
    keyed = [frame(16, 12, 2, 8)] + [somewhere(16, 12, 2, 8, k % 3, OVER) for k in range(5)]
    for f in keyed:
        f["samples"] = rng.integers(0, 2, f["samples"].shape) * 200
    animation("rgb8_key", 16, 12, 2, 8, keyed, key=(200, 0, 200))
    animation("gray8", 19, 14, 0, 8, [frame(19, 14, 0, 8)] + [somewhere(19, 14, 0, 8, NONE, SOURCE) for _ in range(3)])
    animation("gray1", 19, 14, 0, 1, [frame(19, 14, 0, 1)] + [somewhere(19, 14, 0, 1, NONE, SOURCE) for _ in range(3)], checks=dict(check_ffmpeg=False))   # ffmpeg: not implemented
    animation("graya8_il", 19, 14, 4, 8, [frame(19, 14, 4, 8)] + [somewhere(19, 14, 4, 8, k % 3, OVER) for k in range(5)], interlace=True)
    animation("pal4", 22, 15, 3, 4, [frame(22, 15, 3, 4)] + [somewhere(22, 15, 3, 4, k % 3, OVER) for k in range(5)],
              plte=rng.integers(0, 256, (16, 3)), palpha=list(range(0, 256, 23)), twin=True)
    animation("pal8", 22, 15, 3, 8, [frame(22, 15, 3, 8)] + [somewhere(22, 15, 3, 8, NONE, SOURCE) for _ in range(4)], plte=rng.integers(0, 256, (256, 3)))
    # the picture other programs show is not a frame; the first frame does not cover the canvas
    animation("default_apart", 24, 18, 6, 8, [somewhere(24, 18, 6, 8, k % 3, SOURCE) for k in (2, 0, 1, 2, 0)], default=samples(24, 18, 6, 8), plays=3)
    animation("default_one", 9, 7, 2, 8, [frame(4, 5, 2, 8, 3, 1)], default=samples(9, 7, 2, 8), plays=1)
    animation("one", 9, 7, 6, 8, [frame(9, 7, 6, 8)])
    # delays as fractions, zero, and with a denominator of zero (= 100)
    animation("delays", 6, 5, 2, 8, [frame(6, 5, 2, 8, num=n, den=d) for n, d in ((1, 3), (7, 0), (0, 0), (0, 5), (65535, 1), (1, 65535), (83, 500))], plays=65536,
              checks=dict(check_ffmpeg=False))   # ffmpeg's writer complains about frames that last no time
    # many small chunks, some empty, others between them
    animation("small_chunks", W, H, 6, 8, [frame(W, H, 6, 8), somewhere(W, H, 6, 8, NONE, SOURCE), somewhere(W, H, 6, 8, NONE, SOURCE)], data_chunk=11,
              between=chunk(b"tEXt", b"Comment\0between"), empty_chunks=True)

    # as ComfyUI writes them: RGB pictures through Pillow, which keeps the changed rectangle and joins equal frames
    w, h = 48, 36
    yy, xx = np.mgrid[0:h, 0:w]
    base = np.stack([xx * 5, yy * 7, (xx + yy) * 3], 2).astype(np.uint8)
    pictures = []
    for k in range(6):
        p = base.copy()
        at = 4 + 6 * min(k, 4)
        p[at:at + 9, at + 2:at + 14] = (250, 40 * min(k, 4), 10)
        pictures.append(p)
    for name, options in (("pillow_rgb", dict(compress_level=4)), ("pillow_rgb_default_image", dict(compress_level=4, default_image=True))):
        b = io.BytesIO()
        images = [Image.fromarray(p) for p in pictures]
        images[0].save(b, "PNG", save_all=True, duration=int(1000.0 / 6), append_images=images[1:], **options)
        png = b.getvalue()
        listed, p = [], 8
        while p < len(png):
            n, tag = struct.unpack(">I4s", png[p:p + 8])
            if tag == b"fcTL":
                _, fw, fh, x, y, num, den, dispose, blend = struct.unpack(">IIIIIHHBB", png[p + 8:p + 34])
                listed.append((x, y, fw, fh, ms(num, den), dispose, blend))
            p += 12 + n
        apart = "default_image" in options
        shown = [np.concatenate([q, np.full((h, w, 1), 255, np.uint8)], 2).astype(np.int64) for q in pictures[1 if apart else 0:5]]   # the last two are equal: one frame
        record(name, png, w, h, 0, listed, np.stack(shown), default_apart=apart, check_ffmpeg=not apart)

    # an acTL chunk behind the picture's data: not an animation
    s = samples(9, 7, 2, 8)
    data = zlib_of(s, 2, 8, False)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 9, 7, 8, 2, 0, 0, 0)) + chunk(b"IDAT", data) + chunk(b"acTL", struct.pack(">II", 2, 0)) + chunk(b"IEND", b"")
    record("control_too_late", png, 9, 7, -1, [(0, 0, 9, 7, 0, 0, 0)], to_rgba(s, 2, 8)[0][None], check_ffmpeg=False, pillow=False)

    with open(os.path.join(OUT, "files.tsv"), "w", newline="\n") as f:
        f.write("\n".join(table) + "\n")
    print(len(table), "files,", sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT)), "bytes")


if __name__ == "__main__":
    sys.exit(main())

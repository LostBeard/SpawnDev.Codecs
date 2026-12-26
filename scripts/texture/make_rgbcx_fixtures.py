"""Fixtures for BcnEncodeOptions: what rgbcx (bc7enc_rdo, MIT or public domain) writes, for BcnEncoderGpu to match bit for bit.

Usage: py -3.13 -P make_rgbcx_fixtures.py [bcref.dll]          (bcref/build.bat builds it)

Writes TestData/BcnEnc/: levels.rgba.gz, a 256x256 RGBA picture of all kinds of 4x4 blocks (random, one colour, along a line, gray, nearly flat, two and four colours, partly black, ramps,
extreme values, pieces of a film frame), and levels.tsv, a line a case: format, width and height of the piece of it that is coded (its upper left corner; not always whole blocks),
level, three colours, transparent black, interpolation, channel radius, channel modes, and the SHA-256 of the blocks (the first 16 bytes).
"""
import ctypes
import gzip
import hashlib
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData"))
SIDE = 256


def block(rng, kind):
    a, b = rng.integers(0, 256, 3), rng.integers(0, 256, 3)
    x = np.arange(16)
    if kind == 0:
        v = rng.integers(0, 256, (16, 3))
    elif kind == 1:
        v = np.repeat(a[None], 16, 0)
    elif kind == 2:
        v = a + (b - a) * rng.random((16, 1)) + rng.normal(0, rng.choice([0, 1, 4, 12]), (16, 3))
    elif kind == 3:
        v = np.repeat(rng.integers(0, 256, (16, 1)), 3, 1)
    elif kind == 4:
        v = np.repeat(a[:1], 16)[:, None] + rng.integers(0, rng.choice([2, 3, 9]), (16, 1)) * np.ones((1, 3), np.int64)
    elif kind == 5:
        v = np.where(rng.random((16, 1)) < rng.random(), a, b)
    elif kind == 6:
        v = np.where(rng.random((16, 1)) < .3, rng.integers(0, 4, (16, 3)), a + rng.normal(0, 20, (16, 3)))
    elif kind == 7:
        v = a + rng.integers(-3, 4, (16, 3))
    elif kind == 8:
        v = a + (b - a) * ((x % 4) * rng.random() + (x // 4) * rng.random())[:, None] / 6
    elif kind == 9:
        v = np.where(rng.random((16, 1)) < .5, rng.integers(0, 5, (16, 3)), np.where(rng.random((16, 1)) < .5, a, b))
    elif kind == 10:
        v = rng.integers(0, 256, (4, 3))[rng.integers(0, 4, 16)]
    else:
        v = rng.integers(0, 2, (16, 3)) * 255
    return np.clip(np.round(v), 0, 255).astype(np.uint8)


def picture():
    rng = np.random.default_rng(0xBC13)
    film = np.asarray(Image.open(os.path.join(DATA, "bbb_first_frame_visual.png")).convert("RGB"))
    out = np.zeros((SIDE, SIDE, 4), np.uint8)
    n = 0
    for y in range(0, SIDE, 4):
        for x in range(0, SIDE, 4):
            kind = n % 17
            n += 1
            if kind < 12:
                out[y:y + 4, x:x + 4, :3] = block(rng, kind).reshape(4, 4, 3)
            else:
                fy, fx = rng.integers(0, film.shape[0] - 4), rng.integers(0, film.shape[1] - 4)
                out[y:y + 4, x:x + 4, :3] = film[fy:fy + 4, fx:fx + 4]
            out[y:y + 4, x:x + 4, 3] = block(rng, int(rng.integers(0, 12))).reshape(4, 4, 3)[..., 0]
    return out


def blocks_of(p):
    """n x 16 x 4 (edge pixels repeated)"""
    h, w = p.shape[:2]
    p = np.pad(p, ((0, -h % 4), (0, -w % 4), (0, 0)), mode="edge")
    h, w = p.shape[:2]
    return np.ascontiguousarray(p.reshape(h // 4, 4, w // 4, 4, 4).transpose(0, 2, 1, 3, 4).reshape(-1, 16, 4))


class Reference:
    def __init__(self, path):
        self.dll = ctypes.CDLL(path)

    def encode(self, p, form, level, three, black, interpolation, radius, modes):
        b = blocks_of(p)
        n, size = len(b), 8 if form in ("bc1", "bc4") else 16
        out = np.zeros((n, size), np.uint8)
        src, dst = b.ctypes.data, out.ctypes.data
        self.dll.bc_init(interpolation)
        if form in ("bc1", "bc3"):
            colour = np.zeros((n, 8), np.uint8)
            allow = form == "bc1"
            self.dll.bc1_blocks(level, ctypes.c_void_p(src), ctypes.c_void_p(colour.ctypes.data), n, int(three and allow), int(black and allow))
            out[:, -8:] = colour
        channels = {"bc1": (), "bc3": (3,), "bc4": (0,), "bc5": (0, 1)}[form]
        for k, channel in enumerate(channels):
            self.dll.bc4_blocks(ctypes.c_void_p(src), ctypes.c_void_p(dst + 8 * k), size, n, channel, radius, modes)
        return out.tobytes()


def cases():
    whole, part, tiny = (SIDE, SIDE), (126, 127), (30, 18)
    for level in range(19):
        size = whole if level < 13 else part
        for three, black in ((1, 0), (0, 0), (1, 1), (0, 1)) if level >= 5 else ((1, 0),):
            yield ("bc1", *size, level, three, black, 0, 3, 3)
        for interpolation in (1, 2, 3):
            yield ("bc1", *(part if level < 13 else tiny), level, 1, interpolation & 1, interpolation, 3, 3)
    for level, radius, modes in ((0, -1, 3), (5, 0, 3), (10, 3, 3), (12, 5, 1), (18, 1, 2)):
        yield ("bc3", *part, level, 1, 1, level % 4, radius, modes)
    for form in ("bc4", "bc5"):
        for radius in (-1, 0, 1, 2, 3, 5, 8, 16):
            for modes in (1, 2, 3) if radius >= 0 else (3,):
                yield (form, *(whole if radius < 4 else part), 10, 1, 0, 0, radius, modes)
        for modes in (1, 2, 3):
            yield (form, *tiny, 10, 1, 0, 0, 255, modes)


def main():
    ref = Reference(sys.argv[1] if len(sys.argv) > 1 else "D:/users/tj/Projects/_refs/bcref/bcref.dll")
    p = picture()
    with gzip.GzipFile(os.path.join(DATA, "BcnEnc", "levels.rgba.gz"), "wb", mtime=0) as f:
        f.write(p.tobytes())
    rows = []
    for form, w, h, *settings in cases():
        data = ref.encode(p[:h, :w], form, *settings)
        rows.append("\t".join(map(str, (form, w, h, *settings, hashlib.sha256(data).hexdigest()[:32]))))
    with open(os.path.join(DATA, "BcnEnc", "levels.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(rows), "cases")


if __name__ == "__main__":
    main()

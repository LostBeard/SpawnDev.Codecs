"""Fixtures for libwebp's other colour conversions and its presets: what libwebp 1.6.0 (webp_reference.py) makes of RGBA pictures.

Writes to SpawnDev.Codecs.Demo.Shared/TestData/WebPLossyOptions:
  import.tsv    picture, width, height, conversion ("sharp", or the strength of the noise), SHA-256 of the planes Y, U, V, alpha
  pictures.tsv  picture, width, height, preset, settings (libwebp's names), length and SHA-256 of the VP8 chunk's payload
Pictures: those of WebPRgbToYuv; "procedural" and "stripes" are formulas the tests have too.

Usage: py -3.13 -P make_webp_import_fixtures.py
"""
import gzip
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import webp_reference as ref  # noqa: E402

DATA = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData"))
OUT = os.path.join(DATA, "WebPLossyOptions")


def procedural(w, h):
    """make_webp_rgb2yuv_fixtures.py's picture."""
    y, x = np.mgrid[0:h, 0:w].astype(np.int64)
    r2 = min(w, h) ** 2
    d2 = (2 * x - w) ** 2 + (2 * y - h) ** 2
    a = np.where(9 * d2 < 4 * r2, 255, np.where(121 * d2 < 100 * r2, 97, 0))
    hole = ((x >> 3) % 5 < 3) & ((y >> 3) % 3 == 1) & (9 * d2 >= 4 * r2)
    return np.stack([(x * 5 + y * 3) & 255, ((x ^ y) * 7) & 255, ((x * y) >> 3) & 255, np.where(hole, 0, a)], -1).astype(np.uint8)


def stripes(w, h):
    """Green on magenta: the sharp conversion needs all its rounds."""
    y, x = np.mgrid[0:h, 0:w]
    on = ((x // 3 + y // 2) & 1) * 255
    return np.stack([on, 255 - on, on, np.full_like(on, 255)], -1).astype(np.uint8)


pictures = {}
for line in open(os.path.join(DATA, "WebPRgbToYuv", "manifest.tsv")):
    name, w, h = line.split()[:3]
    w, h = int(w), int(h)
    path = os.path.join(DATA, "WebPRgbToYuv", name + ".rgba.gz")
    if os.path.exists(path):
        pictures[name] = np.frombuffer(gzip.open(path).read(), np.uint8).reshape(h, w, 4)
for w, h in ((640, 480), (1920, 1080)):
    pictures[f"procedural_{w}x{h}"] = procedural(w, h)
for w, h in ((75, 51), (333, 200), (1000, 600)):
    pictures[f"stripes_{w}x{h}"] = stripes(w, h)

with open(os.path.join(OUT, "import.tsv"), "w", newline="\n") as f:
    count = 0
    for name, rgba in pictures.items():
        h, w = rgba.shape[:2]
        for how in ("sharp", 1.0, 0.84, 0.5):
            planes = ref.import_rgba(rgba, 1) if how == "sharp" else ref.import_rgba(rgba, 2, how)
            f.write(f"{name}\t{w}\t{h}\t{how}\t{hashlib.sha256(b''.join(p.tobytes() for p in planes)).hexdigest()}\n")
            count += 1


def vp8_payload(data):
    at = 12
    while data[at:at + 4] != b"VP8 ":
        size = int.from_bytes(data[at + 4:at + 8], "little")
        at += 8 + size + (size & 1)
    return data[at + 8:at + 8 + int.from_bytes(data[at + 4:at + 8], "little")]


CASES = [(preset, dict(quality=q)) for preset in ref.PRESETS for q in (75.0, 20.0, 100.0)]
CASES += [("photo", dict(quality=50.0, method=m)) for m in (0, 2, 6)]
CASES += [("default", s) for s in (
    dict(use_sharp_yuv=1), dict(use_sharp_yuv=1, preprocessing=2), dict(use_sharp_yuv=1, quality=95.0, method=6), dict(preprocessing=3, quality=10.0),
    dict(use_sharp_yuv=1, exact=1), dict(preprocessing=2, exact=1), dict(autofilter=1, use_sharp_yuv=1), dict(partitions=2, method=1, preprocessing=2))]
with open(os.path.join(OUT, "pictures.tsv"), "w", newline="\n") as f:
    files = 0
    for name, rgba in pictures.items():
        h, w = rgba.shape[:2]
        if w == 1920 or name.split("_")[-1] in ("disc", "noise"):
            continue
        for preset, settings in CASES:
            payload = vp8_payload(ref.encode_rgba(rgba, ref.config(preset, **settings))[0])
            text = ";".join(f"{k}={v}" for k, v in settings.items())
            f.write(f"{name}\t{w}\t{h}\t{preset}\t{text}\t{len(payload)}\t{hashlib.sha256(payload).hexdigest()}\n")
            files += 1
print(count, "conversions,", files, "files,", os.path.getsize(os.path.join(OUT, "import.tsv")) + os.path.getsize(os.path.join(OUT, "pictures.tsv")), "bytes")

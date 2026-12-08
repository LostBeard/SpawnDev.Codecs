"""ALPH payloads written by libwebp's own EncodeAlpha, for the byte-parity port of its VP8L path (Plans/PLAN-Image-Codecs.md,
"ALPH byte parity with libwebp").

For every source plane and every method 0..6, a lossy WebP is encoded by libwebp 1.6.0 (the oracle venv's `webp` package,
WebPEncode) with alpha_quality 100 (no level reduction), alpha_filtering 1 (fast: libwebp's default and what
WebPAnimEncoder / Pillow / ComfyUI use), alpha_compression 1 (lossless), and the ALPH chunk's payload (header byte + the
headerless VP8L stream, or the raw plane) is taken from the file. The payload depends on the plane and the method only
(EncodeAlpha: effort level = method, lossless quality 8 x method), so the RGB under it is a constant grey.

Writes into SpawnDev.Codecs.Demo.Shared/TestData/WebPAlphLibwebp/:
  <plane>.alpha8.gz       the plane (width x height bytes)
  <plane>_m<M>.alph       libwebp's ALPH payload at method M
  manifest.tsv            plane, width, height, method, payload length, header byte (filter in bits 2..3, method in 0..1)

Planes: masks (2 values, the blended sub-frames of an animation), few-valued steps, smooth ramps, noise, small and odd
sizes, single rows / columns; plus, with --planes DIR, every DIR/<name>_<w>x<h>.alpha8 (real planes, e.g. dumped from
the animation encoder's blended frames of a SpawnGen clip).
"""
import argparse
import gzip
import os
import re
import struct
import sys

import numpy as np
from webp import ffi, lib

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPAlphLibwebp"))


def synthetic_planes():
    rnd = np.random.RandomState(1208)
    planes = []

    def add(name, a):
        planes.append((name, np.ascontiguousarray(a.astype(np.uint8))))

    # masks: an opaque sprite / unchanged blocks on transparency (what blended sub-frames carry)
    h, w = 45, 61
    m = np.zeros((h, w), np.uint8)
    m[8:30, 10:40] = 255
    m[20:44, 33:60] = 255
    add("mask_61x45", m)
    blocks = (rnd.rand(64 // 8, 96 // 8) > 0.6).astype(np.uint8) * 255
    add("blocks8_96x64", np.kron(blocks, np.ones((8, 8), np.uint8)))
    blocks = (rnd.rand(352 // 8, 512 // 8) > 0.7).astype(np.uint8) * 255
    add("blocks8_512x352", np.kron(blocks, np.ones((8, 8), np.uint8)))
    add("flat255_32x24", np.full((24, 32), 255))
    add("flat0_17x11", np.zeros((11, 17)))
    # few values (palette <= 16 and above), smooth, noise
    y, x = np.mgrid[0:40, 0:50]
    add("steps4_50x40", (x // 13) * 85)
    add("steps16_50x40", ((x + y) * 16 // 90) * 17)
    add("steps40_64x48", np.mgrid[0:48, 0:64][1] * 40 // 64 * 6)
    y, x = np.mgrid[0:48, 0:64]
    add("smooth_64x48", 128 + 100 * np.sin(x / 9.0) * np.cos(y / 7.0))
    add("noise_33x29", rnd.randint(0, 256, (29, 33)))
    add("noise16_40x30", rnd.randint(0, 16, (30, 40)) * 17)
    # soft edges (anti-aliased sprite)
    y, x = np.mgrid[0:60, 0:80]
    d = np.sqrt((x - 40.0) ** 2 + (y - 30.0) ** 2)
    add("disc_80x60", np.clip((24 - d) * 64, 0, 255))
    # sizes
    add("one_1x1", np.array([[200]]))
    add("tall_1x37", rnd.randint(0, 2, (37, 1)) * 255)
    add("wide_41x1", rnd.randint(0, 3, (1, 41)) * 120)
    add("odd_7x5", rnd.randint(0, 256, (5, 7)))
    return planes


def real_planes(d):
    out = []
    for f in sorted(os.listdir(d)):
        m = re.match(r"(.+)_(\d+)x(\d+)\.alpha8$", f)
        if not m:
            continue
        w, h = int(m.group(2)), int(m.group(3))
        a = np.frombuffer(open(os.path.join(d, f), "rb").read(), np.uint8)
        assert a.size == w * h, f
        out.append((f"{m.group(1)}_{w}x{h}", a.reshape(h, w)))
    return out


def alph_payload(plane, method):
    h, w = plane.shape
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = 128
    rgba[..., 3] = plane
    rgba = np.ascontiguousarray(rgba)
    config = ffi.new("WebPConfig*")
    assert lib.WebPConfigPreset(config, lib.WEBP_PRESET_DEFAULT, 75.0)
    config.method = method
    config.alpha_quality = 100
    config.alpha_filtering = 1
    config.alpha_compression = 1
    assert lib.WebPValidateConfig(config)
    pic = ffi.new("WebPPicture*")
    assert lib.WebPPictureInit(pic)
    pic.width, pic.height, pic.use_argb = w, h, 0
    buf = ffi.from_buffer(rgba)
    assert lib.WebPPictureImportRGBA(pic, ffi.cast("uint8_t*", buf), w * 4)
    writer = ffi.new("WebPMemoryWriter*")
    lib.WebPMemoryWriterInit(writer)
    pic.writer = lib.WebPMemoryWrite
    pic.custom_ptr = writer
    ok = lib.WebPEncode(config, pic)
    data = bytes(ffi.buffer(writer.mem, writer.size))
    lib.WebPMemoryWriterClear(writer)
    lib.WebPPictureFree(pic)
    assert ok, f"WebPEncode failed {w}x{h} m{method}"
    # the ALPH chunk of the VP8X file
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    i = 12
    while i + 8 <= len(data):
        tag, size = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        if tag == b"ALPH":
            return data[i + 8:i + 8 + size]
        i += 8 + size + (size & 1)
    return None  # an opaque plane: no ALPH chunk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--planes", help="a directory of real planes <name>_<w>x<h>.alpha8")
    args = ap.parse_args()
    planes = synthetic_planes()
    if args.planes:
        planes += real_planes(args.planes)
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for name, plane in planes:
        h, w = plane.shape
        with gzip.GzipFile(os.path.join(OUT, name + ".alpha8.gz"), "wb", mtime=0) as g:
            g.write(plane.tobytes())
        for method in range(7):
            p = alph_payload(plane, method)
            if p is None:
                continue  # fully opaque: libwebp writes no ALPH (the port's caller decides that, not the coder)
            open(os.path.join(OUT, f"{name}_m{method}.alph"), "wb").write(p)
            rows.append(f"{name}\t{w}\t{h}\t{method}\t{len(p)}\t{p[0]}")
    with open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{len(rows)} payloads from {len(planes)} planes into {OUT}")


if __name__ == "__main__":
    sys.exit(main())

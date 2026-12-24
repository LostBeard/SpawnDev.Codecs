"""Fixtures for BC6H, BC2 and the signed BC4 / BC5: TestData/BcnHalf.

usage: py -3.13 -P make_bc6h_fixtures.py <TestData folder> <texconv.exe> <folder with the HDR photos>

The references are Microsoft's texconv (DirectXTex, https://github.com/microsoft/DirectXTex, release dec2026, on the
CPU: -nogpu) and, as a second decoder, Pillow's DDS reader. Pillow shows BC6H as RGB8 (cut to 0..1): its bytes must be the ones
texconv's floats round or cut to (within its own rounding on the way). The photos are Poly Haven's venice_sunset_1k.hdr and
kloofendal_48d_partly_cloudy_puresky_1k.hdr (https://polyhaven.com, CC0); small crops of them are kept.

manifest.tsv: kind, name, format, width, height
  decode  <name>.<format> are blocks, <name>.<format>.gz the pixels they decode to: RGBA16F (bc6hu, bc6hs), RGBA8 (bc2),
          signed bytes RGBA (bc4s, bc5s)
  encode  <name>.rgba16f.gz is a picture, <name>.<format> the blocks DirectXTex's encoder makes of it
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

DXGI = {"rgba16f": (10, "R16G16B16A16_FLOAT", 8), "rgba8": (28, "R8G8B8A8_UNORM", 4), "rgba32f": (2, "R32G32B32A32_FLOAT", 16),
        "bc2": (74, "BC2_UNORM", 0), "bc4s": (81, "BC4_SNORM", 0), "bc5s": (84, "BC5_SNORM", 0),
        "bc6hu": (95, "BC6H_UF16", 0), "bc6hs": (96, "BC6H_SF16", 0)}


def dds(w, h, fmt, data):
    code, _, bytes_per_pixel = DXGI[fmt]
    head = struct.pack("<4sIIIIIII44x", b"DDS ", 124, 0x1007 | (8 if bytes_per_pixel else 0x80000), h, w, bytes_per_pixel * w or len(data), 1, 1)
    head += struct.pack("<II4sIIIII", 32, 4, b"DX10", 0, 0, 0, 0, 0) + struct.pack("<IIIII", 0x1000, 0, 0, 0, 0)
    return head + struct.pack("<IIIII", code, 3, 0, 1, 0) + data


def texconv(w, h, src, data, dst):
    with tempfile.TemporaryDirectory() as folder:
        path, out = os.path.join(folder, "in.dds"), os.path.join(folder, "out")
        os.mkdir(out)
        with open(path, "wb") as f:
            f.write(dds(w, h, src, data))
        run = subprocess.run([sys.argv[2], "-nologo", "-y", "-nogpu", "-dx10", "-m", "1", "-f", DXGI[dst][1], "-o", out, path], capture_output=True, text=True)
        assert run.returncode == 0, run.stdout + run.stderr
        with open(os.path.join(out, "in.dds"), "rb") as f:
            d = f.read()
    assert struct.unpack_from("<II", d, 12) == (h, w) and struct.unpack_from("<I", d, 128)[0] == DXGI[dst][0]
    return d[148:]


def pillow(w, h, fmt, data):
    image = Image.open(io.BytesIO(dds(w, h, fmt, data)))
    return image.mode, np.asarray(image)


def radiance(path):
    """A Radiance .hdr file (new run-length coding) as float RGB."""
    d = open(path, "rb").read()
    at = d.index(b"\n\n") + 2
    end = d.index(b"\n", at)
    size = d[at:end].split()
    h, w, at = int(size[1]), int(size[3]), end + 1
    e = np.zeros((h, w, 4), np.uint8)
    for y in range(h):
        assert d[at] == 2 and d[at + 1] == 2 and (d[at + 2] << 8 | d[at + 3]) == w
        at += 4
        for c in range(4):
            x = 0
            while x < w:
                n = d[at]
                at += 1
                if n > 128:
                    e[y, x:x + n - 128, c] = d[at]
                    at, x = at + 1, x + n - 128
                else:
                    e[y, x:x + n, c] = np.frombuffer(d, np.uint8, n, at)
                    at, x = at + n, x + n
    scale = np.where(e[..., 3] == 0, 0.0, np.ldexp(1.0, e[..., 3].astype(np.int32) - 136))
    return e[..., :3] * scale[..., None]


def main():
    root = os.path.join(sys.argv[1], "BcnHalf")
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(0xBC6)
    rows = []

    def save(name, data):
        with open(os.path.join(root, name), "wb") as f:
            f.write(data)

    def save_gz(name, data):
        with gzip.GzipFile(os.path.join(root, name + ".gz"), "wb", mtime=0) as f:
            f.write(data)

    def decode_case(name, fmt, w, h, blocks):
        blocks = np.ascontiguousarray(blocks)
        n = ((w + 3) // 4) * ((h + 3) // 4)
        assert blocks.nbytes == n * (8 if fmt == "bc4s" else 16)
        target = {"bc6hu": "rgba16f", "bc6hs": "rgba16f", "bc2": "rgba8"}.get(fmt, "rgba32f")
        out = texconv(w, h, fmt, blocks.tobytes(), target)
        if fmt in ("bc6hu", "bc6hs"):
            got = np.frombuffer(out, np.float16).reshape(h, w, 4).astype(np.float64)
            assert (got[..., 3] == 1).all()
            mode, second = pillow(w, h, fmt, blocks.tobytes())
            assert mode == "RGB"
            want = np.clip(np.nan_to_num(got[..., :3], posinf=1e9, neginf=-1e9), 0, 1) * 255
            off = np.abs(second.astype(np.float64) - want)
            if fmt == "bc6hs":
                # Pillow 12.1.1 does not extend the sign of base + difference (BcnDecode.c, "apply deltas"), as the format
                # asks for in signed blocks (DirectXTex's TransformInverse; SwiftShader's BC_Decoder.cpp quotes the
                # specification): it can judge the modes without differences, the one whose base has all 16 bits, and the reserved ones.
                code = np.array([x & 3 if x & 3 < 2 else x & 31 for x in blocks[:, 0].tolist()])
                fair = np.isin(code, [0x1E, 0x03, 0x0F, 0x13, 0x17, 0x1B, 0x1F]).reshape((h + 3) // 4, (w + 3) // 4)
                off = off[np.repeat(np.repeat(fair, 4, 0), 4, 1)[:h, :w]]
            assert off.size > 500 and off.max() <= 1.1, (name, fmt, off.max())
        elif fmt == "bc2":
            # The colours between the endpoints are cut, not rounded, in our decoders as in Pillow's; texconv's differ by up to 1.
            got = np.frombuffer(out, np.uint8).reshape(h, w, 4)
            mode, second = pillow(w, h, fmt, blocks.tobytes())
            assert mode == "RGBA" and (second[..., 3] == got[..., 3]).all() and np.abs(second.astype(int) - got).max() <= 1
            out = second.tobytes()
        else:
            # As floats, and rounded here: texconv's own way to signed bytes makes 8 of an exact 9. It copies BC4's channel to all three.
            values = np.rint(np.frombuffer(out, np.float32).reshape(h, w, 4).astype(np.float64) * 127).astype(np.int8)
            values[..., 2:] = 0, 127
            if fmt == "bc4s":
                values[..., 1] = 0
            out = values.tobytes()
        if fmt == "bc5s":
            # Pillow adds 128 to the signed values, cuts the ones between the ends, and has -128 as an end where DXGI has -127:
            # less than 1 off for each.
            got = np.frombuffer(out, np.int8).reshape(h, w, 4).astype(int)
            mode, second = pillow(w, h, fmt, blocks.tobytes())
            assert np.abs(second[..., :2].astype(int) - 128 - got[..., :2]).max() < 2.5
        save(f"{name}.{fmt}", blocks.tobytes())
        save_gz(f"{name}.{fmt}.pixels", out)
        rows.append(f"decode\t{name}\t{fmt}\t{w}\t{h}")

    # Every mode of BC6H, the four reserved codes among them, 32 random blocks each; and a picture that is no multiple of 4.
    codes = [0x00, 0x01, 0x02, 0x06, 0x0A, 0x0E, 0x12, 0x16, 0x1A, 0x1E, 0x03, 0x07, 0x0B, 0x0F, 0x13, 0x17, 0x1B, 0x1F]
    for fmt in ("bc6hu", "bc6hs"):
        for name, w, h in (("modes", 96, 96), ("edge", 37, 21)):
            n = ((w + 3) // 4) * ((h + 3) // 4)
            blocks = rng.integers(0, 256, (n, 16), dtype=np.uint8)
            for b in range(n):
                code = codes[b % 18]
                mask = 3 if code < 2 else 31
                blocks[b, 0] = (int(blocks[b, 0]) & ~mask) | code
            decode_case(name, fmt, w, h, blocks)
    for fmt, size in (("bc2", 16), ("bc4s", 8), ("bc5s", 16)):
        for name, w, h in (("random", 64, 64), ("edge", 37, 21)):
            n = ((w + 3) // 4) * ((h + 3) // 4)
            blocks = rng.integers(0, 256, (n, size), dtype=np.uint8)
            if fmt != "bc2" and name == "random":
                blocks[0, :2], blocks[1, :2], blocks[2, :2], blocks[3, :2] = (0x80, 0x81), (0x81, 0x80), (0x80, 0x80), (0x7F, 0x80)
            decode_case(name, fmt, w, h, blocks)

    def encode_case(name, fmt, rgb):
        h, w = rgb.shape[:2]
        rgba = np.ones((h, w, 4), np.float32)
        rgba[..., :3] = rgb
        half = rgba.astype(np.float16)
        save_gz(f"{name}.rgba16f", half.tobytes())
        save(f"{name}.{fmt}", texconv(w, h, "rgba16f", half.tobytes(), fmt))
        rows.append(f"encode\t{name}\t{fmt}\t{w}\t{h}")

    venice = radiance(os.path.join(sys.argv[3], "venice_sunset_1k.hdr"))
    sky = radiance(os.path.join(sys.argv[3], "kloofendal_48d_partly_cloudy_puresky_1k.hdr"))
    encode_case("venice", "bc6hu", venice[232:328, 200:328])
    encode_case("sun", "bc6hu", venice[176:272, 480:608])
    encode_case("sky", "bc6hu", sky[140:236, 300:428])
    y, x = np.mgrid[0:64, 0:96]
    encode_case("ramps", "bc6hu", np.stack([np.exp2(x / 12 - 4), np.exp2(y / 10 - 3), (x + y) / 40], -1))
    crop = venice[228:332, 196:332]
    sums = np.cumsum(np.cumsum(np.pad(crop, ((1, 0), (1, 0), (0, 0))), 0), 1)
    box = (sums[9:, 9:] - sums[:-9, 9:] - sums[9:, :-9] + sums[:-9, :-9]) / 81
    encode_case("details", "bc6hs", crop[4:-4, 4:-4] - box)
    encode_case("waves", "bc6hs", np.stack([np.sin(x / 9), np.cos(y / 7), np.sin((x + y) / 11) * 4], -1))

    with open(os.path.join(root, "manifest.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(rows), "cases,", sum(os.path.getsize(os.path.join(root, n)) for n in os.listdir(root)), "bytes")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generates TestData/BmpEnc/ for the tests of Images/Bmp/BmpEncoderGpu.cs, with a BMP writer of its own:

  <picture>.rgba8     the pictures, RGBA8
  profile.icc         a colour profile (Pillow's sRGB)
  cases.json          per case: picture, size, the names and values of BmpEncodeOptions
  <case>.bmp          the file that must come out, byte for byte

Every file is read by Pillow and by ffmpeg, if they know its format, and must have the picture's samples as its channels can say them. The RLE codes come from a search for
the shortest coding, as in the kernels; a plain search with nothing left out must find the same length.

Run:   python -P scripts/images/make_bmp_encoder_fixtures.py        (needs numpy + pillow, and ffmpeg on the path)
"""
import io
import json
import os
import struct
import subprocess

import numpy as np
from PIL import Image, ImageCms

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData")
OUT = os.path.join(DATA, "BmpEnc")
CHUNK = 255
NEVER = 1 << 20

#             bits, (blue, green, red, alpha)
FORMATS = {
    "Bgra32": (32, (8, 8, 8, 8)), "Bgr24": (24, (8, 8, 8, 0)), "Bgrx32": (32, (8, 8, 8, 0)),
    "Rgb565": (16, (5, 6, 5, 0)), "Rgb555": (16, (5, 5, 5, 0)), "Argb1555": (16, (5, 5, 5, 1)), "Argb4444": (16, (4, 4, 4, 4)),
    "Indexed8": (8, None), "Indexed4": (4, None), "Indexed1": (1, None),
}
MASKED = ("Bgra32", "Rgb565", "Argb1555", "Argb4444")


def pictures():
    rng = np.random.default_rng(0x424D50)
    photo = Image.open(os.path.join(DATA, "bbb_first_frame_visual.png")).convert("RGB").resize((37, 21), Image.Resampling.BOX)
    y, x = np.mgrid[0:21, 0:37]
    alpha = (x * 255 // 36 + y * 5) % 256

    def drawing(w, h, count):
        """Rows of runs, of two colours that take turns, and of noise."""
        table = np.concatenate([rng.integers(0, 256, (count, 3)), np.full((count, 1), 255)], axis=1).astype(np.uint8)
        rows = []
        for _ in range(h):
            row = []
            while len(row) < w:
                kind, length = rng.integers(0, 4), int(rng.integers(1, 40))
                a, b = rng.integers(0, count, 2)
                row += [a] * length if kind == 0 else [a, b] * (length // 2) if kind == 1 else list(rng.integers(0, count, length % 9))
            rows.append(row[:w])
        rows[0] = [0] * w
        return table[np.array(rows)]

    return {
        "photo": np.dstack([np.asarray(photo, np.uint8), alpha.astype(np.uint8)]),
        "draw16": drawing(300, 12, 16), "draw90": drawing(300, 12, 90), "draw5": drawing(255, 6, 5),
        "ink": drawing(45, 10, 2), "dot": np.array([[[9, 130, 250, 255]]], np.uint8), "narrow": drawing(2, 7, 4),
    }


def level(v, bits):
    return (v.astype(np.int64) * ((1 << bits) - 1) + 127) // 255


def indexed(rgba):
    c = (rgba[..., 0].astype(np.int64) << 16) | (rgba[..., 1].astype(np.int64) << 8) | rgba[..., 2]
    table, at = np.unique(c, return_inverse=True)
    return [int(v) for v in table], at.reshape(c.shape)


def shortest(px, four):
    """The length of the shortest coding: all runs and literals from every pixel."""
    n, word, turn = len(px), 4 if four else 2, 2 if four else 1
    d = [0] + [NEVER] * n
    for i in range(n):
        j = i
        while j < n and (j - i < turn or px[j] == px[j - turn]):
            j += 1
            d[j] = min(d[j], d[i] + 2)
        for m in range(3, n - i + 1):
            d[i + m] = min(d[i + m], d[i] + 2 + 2 * ((m + word - 1) // word))
    return d[n]


def rle_chunk(px, four):
    """BmpEncodeKernels.RleCodeKernel and RleWriteKernel."""
    closed, one, run, literal1, literal2, word = 0, NEVER, NEVER, NEVER, NEVER, [NEVER] * 4
    before = older = -1
    choices = []
    for v in px:
        from_one = one if four or v == before else NEVER
        from_run = run if v == (older if four else before) else NEVER
        choice = 1 if from_one <= from_run else 0
        run = min(from_one, from_run)
        third = literal2 if four else literal2 + 2
        word = [word[3] + 2, word[0], word[1], word[2]] if four else [word[1] + 2, word[0], NEVER, NEVER]
        k = 2 if four else 0
        if third <= word[k]:
            word[k] = third
            choice |= 2
        literal2, literal1, one = literal1, closed + 4, closed + 2
        ending, closed = 0, one
        for e, cost in enumerate([run] + word):
            if cost < closed:
                ending, closed = e + 1, cost
        choices.append(choice | ending << 2)
        older, before = before, v

    per_word, third_ends = (4, 4) if four else (2, 2)
    out, end = b"", len(px)
    while end > 0:
        ending = stage = choices[end - 1] >> 2
        start = end - 1
        more = ending != 0
        while more and start > 0:
            if ending == 1:
                more = not choices[start] & 1
                start -= 1
            elif stage == third_ends and choices[start] & 2:
                more = False
                start -= 2
            else:
                start -= 1
                stage = per_word + 1 if stage == 2 else stage - 1
        start = max(start, 0)
        part = px[start:end]
        if ending <= 1:
            pair = (part + part + part)[:2]
            code = bytes([len(part), pair[0] << 4 | (pair[1] if len(part) > 1 else 0) if four else part[0]])
        else:
            padded = part + [0] * (-len(part) % per_word)
            code = bytes([0, len(part)]) + (bytes(a << 4 | b for a, b in zip(padded[::2], padded[1::2])) if four else bytes(padded))
        out = code + out
        end = start
    assert len(out) == closed == shortest(px, four), (len(out), closed, shortest(px, four))
    return out


def write(rgba, icc=b"", Format="Bgra32", Compressed=False, TopDown=False, DotsPerInch=72.0, IccProfile=False):
    h, w = rgba.shape[:2]
    bits, channels = FORMATS[Format]
    profile = icc if IccProfile else b""
    table, rows = [], rgba if TopDown else rgba[::-1]
    if bits <= 8:
        table, at = indexed(rgba)
        assert len(table) <= 1 << bits
        rows = at if TopDown else at[::-1]
    if Compressed:
        lines = []
        for row in rows.tolist():
            lines.append(b"".join(rle_chunk(row[i:i + CHUNK], bits == 4) for i in range(0, w, CHUNK)))
        data = b"\0\0".join(lines) + b"\0\1"
    else:
        lines = []
        for row in rows:
            if bits <= 8:
                each = np.unpackbits(row.astype(np.uint8)[:, None], axis=1)[:, 8 - bits:]
                line = np.packbits(each.reshape(-1)).tobytes()
            elif bits == 24:
                line = row[:, 2::-1].tobytes()
            else:
                b, g, r, a = channels
                v = level(row[:, 2], b) | level(row[:, 1], g) << b | level(row[:, 0], r) << (b + g)
                if a:
                    v |= level(row[:, 3], a) << (b + g + r)
                line = v.astype("<u4" if bits == 32 else "<u2").tobytes()
            lines.append(line + bytes(-len(line) % 4))
        data = b"".join(lines)

    alpha = channels is not None and channels[3] > 0
    size = 124 if profile else 108 if alpha else 40
    masks = b""
    if Format in MASKED or size > 40:
        b, g, r, a = channels if Format in MASKED else (0, 0, 0, 0)
        masks = struct.pack("<3I", ((1 << r) - 1) << (b + g), ((1 << g) - 1) << b, (1 << b) - 1)
        if size > 40:
            masks += struct.pack("<II36x12x", ((1 << a) - 1) << (b + g + r), 0x4D424544 if profile else 0x57696E20)
    start = 14 + 40 + len(masks) + (16 if size == 124 else 0) + 4 * len(table)
    if size == 124:
        masks += struct.pack("<4I", 4, start + len(data) - 14, len(profile), 0)
    metre = round(DotsPerInch / 0.0254)
    compression = (1 if bits == 8 else 2) if Compressed else 3 if Format in MASKED else 0
    file = struct.pack("<2sIII", b"BM", start + len(data) + len(profile), 0, start)
    file += struct.pack("<IiiHHIIiiII", size, w, -h if TopDown else h, 1, bits, compression, len(data), metre, metre, len(table), 0) + masks
    file += b"".join(struct.pack("<I", c) for c in table)
    assert len(file) == start
    return file + data + profile


def judge(name, file, rgba, options):
    """Pillow's and ffmpeg's pictures, brought to the levels of the file's channels."""
    h, w = rgba.shape[:2]
    bits, channels = FORMATS[options.get("Format", "Bgra32")]
    channels = channels or (8, 8, 8, 0)
    levels = [channels[2], channels[1], channels[0]]
    seen = {}
    try:
        image = Image.open(io.BytesIO(file))
        seen["pillow"] = np.asarray(image.convert("RGBA"))
        dpi = options.get("DotsPerInch", 72.0)
        assert abs(image.info.get("dpi", (0, 0))[0] - dpi) < 0.02, (name, image.info)
    except (OSError, ValueError) as e:
        seen["pillow"] = str(e)
    # (16 bits: ffmpeg's samples as they are; its way to 8 bits does not reach 255)
    raw = {(5, 6, 5): "rgb565le", (5, 5, 5): "rgb555le", (4, 4, 4): "rgb444le"}.get(channels[:3], "rgba")
    run = subprocess.run(["ffmpeg", "-v", "error", "-f", "bmp_pipe", "-i", "-", "-f", "rawvideo", "-pix_fmt", raw, "-"], input=file, capture_output=True)
    if len(run.stdout) != h * w * (4 if raw == "rgba" else 2):
        seen["ffmpeg"] = run.stderr.decode()[:90].strip()
    elif raw == "rgba":
        seen["ffmpeg"] = np.frombuffer(run.stdout, np.uint8).reshape(h, w, 4)
    else:
        v, (b, g, r, _) = np.frombuffer(run.stdout, "<u2").reshape(h, w).astype(np.int64), channels
        samples = [(v >> shift & (1 << n) - 1, n) for shift, n in ((b + g, r), (b, g), (0, b))]
        seen["ffmpeg"] = np.dstack([(s * 255 + ((1 << n) - 1) // 2) // ((1 << n) - 1) for s, n in samples] + [np.zeros((h, w), np.int64)])
    words = []
    for who, picture in seen.items():
        if isinstance(picture, str):
            words.append(f"{who}: {picture}")
            continue
        wrong = [int((level(picture[..., c], levels[c]) != level(rgba[..., c], levels[c])).sum()) for c in range(3)]
        assert sum(wrong) == 0, (name, who, wrong)
        same = channels[3] and (level(picture[..., 3], channels[3]) == level(rgba[..., 3], channels[3])).all()
        words.append(f"{who} ok" + (", alpha too" if same else ", without alpha" if channels[3] else ""))
    assert any(not isinstance(p, str) for p in seen.values()), (name, seen)
    print(f"{name:22} {len(file):6} bytes   " + "; ".join(words))


def main():
    os.makedirs(OUT, exist_ok=True)
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    with open(os.path.join(OUT, "profile.icc"), "wb") as f:
        f.write(icc)
    pics = pictures()
    for name, p in pics.items():
        with open(os.path.join(OUT, name + ".rgba8"), "wb") as f:
            f.write(p.tobytes())
    cases = [("photo_" + f.lower(), "photo", {"Format": f}) for f, (bits, _) in FORMATS.items() if bits > 8]
    cases += [
        ("photo_icc", "photo", {"IccProfile": True}), ("photo_24_icc", "photo", {"Format": "Bgr24", "IccProfile": True, "TopDown": True}),
        ("photo_565_icc", "photo", {"Format": "Rgb565", "IccProfile": True}), ("photo_topdown", "photo", {"TopDown": True, "DotsPerInch": 300.0}),
        ("photo_nodpi", "photo", {"Format": "Bgr24", "DotsPerInch": 0.0}),
        ("dot_32", "dot", {}), ("dot_1", "dot", {"Format": "Indexed1"}), ("dot_rle4", "dot", {"Format": "Indexed4", "Compressed": True}),
        ("ink_1", "ink", {"Format": "Indexed1"}), ("ink_1_topdown", "ink", {"Format": "Indexed1", "TopDown": True}),
        ("ink_4", "ink", {"Format": "Indexed4"}), ("ink_rle4", "ink", {"Format": "Indexed4", "Compressed": True}),
        ("draw16_4", "draw16", {"Format": "Indexed4"}), ("draw16_rle4", "draw16", {"Format": "Indexed4", "Compressed": True}),
        ("draw16_rle8", "draw16", {"Format": "Indexed8", "Compressed": True}), ("draw90_8", "draw90", {"Format": "Indexed8"}),
        ("draw90_rle8", "draw90", {"Format": "Indexed8", "Compressed": True, "DotsPerInch": 96.0}),
        ("draw90_rle8_icc", "draw90", {"Format": "Indexed8", "Compressed": True, "IccProfile": True}),
        ("draw5_rle4", "draw5", {"Format": "Indexed4", "Compressed": True}), ("draw5_rle8", "draw5", {"Format": "Indexed8", "Compressed": True}),
        ("narrow_rle4", "narrow", {"Format": "Indexed4", "Compressed": True}), ("narrow_rle8", "narrow", {"Format": "Indexed8", "Compressed": True}),
    ]
    listed = []
    for name, picture, options in cases:
        rgba = pics[picture]
        file = write(rgba, icc, **options)
        judge(name, file, rgba, options)
        with open(os.path.join(OUT, name + ".bmp"), "wb") as f:
            f.write(file)
        listed.append({"Name": name, "Picture": picture, "Width": rgba.shape[1], "Height": rgba.shape[0], **options})
    with open(os.path.join(OUT, "cases.json"), "w", newline="\n") as f:
        f.write("[\n" + ",\n".join(" " + json.dumps(c) for c in listed) + "\n]\n")


if __name__ == "__main__":
    main()

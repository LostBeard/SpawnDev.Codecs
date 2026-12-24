"""Fixtures for DeflateEncoderGpu: what zlib 1.3.1 (zlib_reference.py) makes of the same data with the same settings.

Writes SpawnDev.Codecs.Demo.Shared/TestData/Zlib/:
  text.bin.gz, photo.bin.gz  sources: 60000 bytes of this repository's documentation, and rows of a picture of TestData/PngPhoto behind PNG's Paeth filter.
                             They are only written when they are missing, so the manifest stays what it is when the documentation changes.
  png.tsv                    zlib streams of that whole picture, for the PNG encoder's Zlib option.
  manifest.tsv               group, data, level, strategy, window bits, memory level, container, dictionary, limits, gzip header, length and SHA-256.

Data and dictionaries are texts of pieces joined by "+", which the test puts together in the same way:
  t<offset>,<length>          bytes of text.bin
  p<offset>,<length>          bytes of photo.bin
  n<seed>,<length>,<values>   noise of so many values (x = 1664525 x + 1013904223; the highest byte modulo values)
  z<value>,<length>           one byte again and again
  c<distance>,<length>        a copy from so far back

Usage: py -3.13 -P make_zlib_fixtures.py
"""
import gzip
import hashlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zlib_reference as ref  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(ROOT, "SpawnDev.Codecs.Demo.Shared", "TestData", "Zlib")
os.makedirs(OUT, exist_ok=True)
assert ref.version() == "1.3.1", ref.version()


def paeth_rows(path, first, count):
    from PIL import Image
    im = Image.open(path).convert("RGB")
    w = im.width
    d = im.tobytes()
    out = bytearray()
    for y in range(first, first + count):
        row, up = d[y * w * 3:(y + 1) * w * 3], d[(y - 1) * w * 3:y * w * 3] if y else bytes(w * 3)
        out.append(4)
        for i in range(w * 3):
            a, b, c = (row[i - 3] if i >= 3 else 0), up[i], (up[i - 3] if i >= 3 else 0)
            p = a + b - c
            pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
            out.append((row[i] - (a if pa <= pb and pa <= pc else b if pb <= pc else c)) & 255)
    return bytes(out)


def source(name, make):
    path = os.path.join(OUT, name + ".bin.gz")
    if not os.path.exists(path):
        open(path, "wb").write(gzip.compress(make(), 9, mtime=0))
    return gzip.open(path).read()


text = source("text", lambda: b"".join(open(os.path.join(ROOT, "Docs", d), "rb").read().replace(b"\r\n", b"\n") for d in ("images.md", "video.md", "audio.md"))[:60000])
photo = source("photo", lambda: paeth_rows(os.path.join(ROOT, "SpawnDev.Codecs.Demo.Shared", "TestData", "PngPhoto", "sdturbo_apple_512_rgb.png"), 200, 64))


def build(spec):
    b = bytearray()
    for piece in spec.split("+") if spec else []:
        v = [int(x) for x in piece[1:].split(",")]
        if piece[0] == "t":
            assert v[0] + v[1] <= len(text)
            b += text[v[0]:v[0] + v[1]]
        elif piece[0] == "p":
            assert v[0] + v[1] <= len(photo)
            b += photo[v[0]:v[0] + v[1]]
        elif piece[0] == "n":
            x = v[0]
            for _ in range(v[1]):
                x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
                b.append((x >> 24) % v[2])
        elif piece[0] == "z":
            b += bytes([v[0]]) * v[1]
        elif piece[0] == "c":
            assert v[0] <= len(b)
            for _ in range(v[1]):
                b.append(b[-v[0]])
    return bytes(b)


cache, rows, seen = {}, [], set()


def data_of(spec):
    if spec not in cache:
        cache[spec] = build(spec)
    return cache[spec]


def add(group, spec, level=6, strategy="default", window=15, memory=8, container="zlib", dictionary="", tuning=None, header=None):
    key = (spec, level, strategy, window, memory, container, dictionary, tuning, repr(header))
    if key in seen:
        return
    seen.add(key)
    if container == "gzip" and header is None:
        header = {}
    out = ref.encode(data_of(spec), level, container, window, memory, strategy, data_of(dictionary), tuning, header)
    h = ";".join(f"{k}={v.hex() if isinstance(v, bytes) else v}" for k, v in (header or {}).items())
    rows.append((group, spec, level, strategy, window, memory, container, dictionary, ",".join(map(str, tuning)) if tuning else "", h, len(out), hashlib.sha256(out).hexdigest()))


STRATEGIES = ["default", "filtered", "huffman", "rle", "fixed"]
MIXED = "t0,20000+n7,15000,256+z0,9000+p0,20000+c30000,3000+n9,8000,3+t100,4000"
random.seed(107)

# every level with every strategy
for spec in ("", "z65,1", "t0,2", "t0,3", "z7,4", "t0,60000", "p0,60000", MIXED, "n1,70000,256", "n2,65535,256", "n3,65536,256", "n4,131070,256", "z0,70000", "n5,30000,3",
             "t0,1000+c1000,60000"):
    for level in range(10):
        for strategy in STRATEGIES:
            if level or strategy == "default":
                add("levels", spec, level, strategy)

# windows and memory levels
for window in range(8, 16):
    for memory in range(1, 10):
        for level in (1, 2, 3, 4, 5, 6, 7, 8, 9):
            if (window + memory + level) % 3 == 0 or (window, memory) in ((8, 1), (9, 9), (15, 9), (15, 1)):
                add("windows", "t1000,30000+n11,6000,256+c9000,4000" if level % 2 else "p5000,30000+z3,2000+n12,9000,4+t0,3000", level, "default", window, memory)
for _ in range(60):
    add("windows", random.choice((MIXED, "n13,50000,256+c500,300+n14,3000,256", "t0,40000+n15,20000,5")), random.randint(1, 9), random.choice(STRATEGIES), random.randint(8, 15), random.randint(1, 9))

# a match as far back as the window allows, near the end of the input, where zlib may have moved its window
for window in (9, 10, 15):
    size = 1 << window
    reach = size - 262
    for base in (0, size, 2 * size, size + 5):
        for shift in (0, 1):
            for tail in (3, 100, 261, 262, 263, 400):
                if window == 15 and tail in (3, 263) and base != size:
                    continue
                n = min(9, tail)
                spec = f"n{window * 1000 + base % 997 + tail},{base + reach + shift},256+c{reach + shift},{n}" + (f"+n{tail + shift + 77},{tail - n},256" if tail > n else "")
                add("reach", spec, random.choice((1, 3)), "default", window)
                add("reach", spec, random.choice((4, 6, 9)), "default", window)

# a preset dictionary
for dictionary in ("t0,1", "t0,2", "t0,3", "t0,700", "t0,32767", "t0,32768", "t0,40000", "p0,50000", "z0,300"):
    for spec in ("", "t0,2", "t200,30000", "p1000,30000", "z0,5000", "t30000,5000+n21,3000,256"):
        for level, strategy, window, container in ((1, "default", 15, "zlib"), (3, "default", 10, "raw"), (6, "default", 15, "raw"), (9, "filtered", 12, "zlib"), (6, "rle", 15, "zlib"),
                                                   (6, "huffman", 15, "raw"), (0, "default", 15, "zlib")):
            if spec in ("t200,30000", "p1000,30000") or random.random() < 0.4:
                add("dictionary", spec, level, strategy, window, 8, container, dictionary)

# containers and gzip headers
for spec in ("", "t0,9", "t0,20000", "n31,9000,256"):
    for level in (0, 1, 6, 9):
        add("containers", spec, level, container="raw")
        add("containers", spec, level, container="gzip")
        add("containers", spec, level, "huffman", container="gzip")
for header in ({"text": 1, "time": 1766534400, "os": 3}, {"name": "données.txt".encode("latin-1")}, {"comment": b"a comment"}, {"extra": b""}, {"extra": bytes(range(256)) * 5, "hcrc": 1},
               {"text": 1, "time": 0xFFFFFFFF, "os": 0, "hcrc": 1, "extra": b"AB\x02\x00xy", "name": b"n", "comment": b"c" * 3000}, {"hcrc": 1}, {"name": b"", "comment": b""}):
    add("containers", "t0,5000", 6, container="gzip", header=header)
    add("containers", "", 9, container="gzip", header=header)

# own limits of the search
for good in (0, 2, 3, 8, 40, 300):
    for lazy in (0, 2, 3, 5, 20, 258, 400):
        for nice in (0, 3, 7, 30, 258):
            for chain in (0, 1, 5, 40):
                if random.random() < 0.2:
                    add("limits", random.choice(("t0,20000", "n41,12000,3", "t0,9000+n42,9000,3+z0,3000+t5000,10000")), random.choice((2, 5)), random.choice(("default", "default", "filtered", "fixed")),
                        tuning=(good, lazy, nice, chain))

# larger than a wave of 4 MB
LARGE = "+".join(["t0,60000+n51,200000,17+p0,90000+c300000,50000+z9,40000+n52,150000,256"] * 1 + [f"c{590000 - 7 * k},{400000 + 1000 * k}+n{60 + k},9000,64" for k in range(12)])
for level, strategy in ((0, "default"), (1, "default"), (3, "default"), (4, "default"), (6, "default"), (9, "default"), (6, "huffman"), (6, "rle")):
    add("large", LARGE, level, strategy)

with open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n", encoding="utf-8") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
groups = {}
for r in rows:
    groups[r[0]] = groups.get(r[0], 0) + 1
print(len(rows), groups, len(data_of(LARGE)))

# png.tsv: the picture of TestData/PngPhoto as Paeth-filtered scanlines, compressed: level, strategy, length and SHA-256 of the zlib stream
rows_ = paeth_rows(os.path.join(ROOT, "SpawnDev.Codecs.Demo.Shared", "TestData", "PngPhoto", "sdturbo_apple_512_rgb.png"), 0, 512)
with open(os.path.join(OUT, "png.tsv"), "w", newline="\n") as f:
    for level, strategy in ((1, "default"), (6, "default"), (6, "filtered"), (9, "default"), (9, "rle")):
        out = ref.encode(rows_, level, strategy=strategy)
        f.write(f"{level}\t{strategy}\t{len(out)}\t{hashlib.sha256(out).hexdigest()}\n")

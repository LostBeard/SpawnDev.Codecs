"""Fixtures for every setting of the lossy WebP encoder: what libwebp 1.6.0 (webp_reference.py) writes for the planes of WebPLossyEnc.

Writes SpawnDev.Codecs.Demo.Shared/TestData/WebPLossyOptions/manifest.tsv: source, width, height, settings (libwebp's names, the ones that
differ from WebPConfigInit's), length and SHA-256 of the file. The files themselves are made again by this script when needed (--dump <folder>).

Usage: py -3.13 -P make_webp_lossy_option_fixtures.py [--dump <folder>]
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
dump = sys.argv[sys.argv.index("--dump") + 1] if "--dump" in sys.argv else None
os.makedirs(OUT, exist_ok=True)

sources = {}
for line in open(os.path.join(DATA, "WebPLossyEnc", "manifest.tsv")):
    _, src, w, h, _, _ = line.split()
    if src not in sources:
        sources[src] = (int(w), int(h), gzip.open(os.path.join(DATA, "WebPLossyEnc", src + ".yuv.gz")).read())

rows, seen = [], set()


def add(src, **settings):
    w, h, planes = sources[src]
    text = ";".join(f"{k.rstrip('_')}={v}" for k, v in settings.items())
    if (src, text) in seen:
        return
    seen.add((src, text))
    data, _ = ref.encode_yuv(planes, w, h, ref.config(**settings))
    rows.append((src, w, h, text, len(data), hashlib.sha256(data).hexdigest()))
    if dump:
        os.makedirs(dump, exist_ok=True)
        open(os.path.join(dump, f"{len(rows) - 1:04d}.webp"), "wb").write(data)


MID, WIDE, GRAPH, BIG = "photo_100x75", "photo_255x129", "graphic_130x66", "photo_640x480"
for src in (MID, WIDE, GRAPH):
    for m in (0, 2, 3, 4, 6):
        for n in (1, 2, 3):
            add(src, method=m, segments=n)
    for v in (0, 1, 25, 80, 100):
        add(src, sns_strength=v)
        add(src, sns_strength=v, method=3)
    for v in range(1, 8):
        add(src, filter_sharpness=v)
        add(src, filter_sharpness=v, filter_strength=100, quality=30.0, method=1)
        add(src, filter_sharpness=v, pass_=3)      # the first pass still filters with sharpness 0
    for v in (0, 20, 60, 100):
        add(src, filter_type=0, filter_strength=v)
    for m in (0, 1, 3, 4, 5):
        for t in (0, 1):
            add(src, autofilter=1, filter_type=t, method=m, quality=40.0)
    for v in (0, 4, 7):
        add(src, autofilter=1, filter_sharpness=v, filter_strength=0)
        add(src, autofilter=1, filter_sharpness=v, quality=5.0)
        add(src, autofilter=1, filter_sharpness=v, quality=99.0)
    for m in range(7):
        for n in (2, 3, 10):
            add(src, pass_=n, method=m)
        add(src, pass_=4, method=m, quality=100.0)   # error diffusion although the quality is above 98
        add(src, partitions=3, method=m)
        add(src, low_memory=1, method=m)
        add(src, low_memory=1, method=m, partitions=2, pass_=3)
        for n in (1, 6):
            add(src, target_size=sources[src][0] * sources[src][1] // 8, method=m, pass_=n)
            add(src, target_PSNR=35.0, method=m, pass_=n)
        add(src, target_size=1500, method=m, pass_=10, low_memory=1)
        add(src, target_PSNR=42.0, method=m, pass_=10, low_memory=1, partitions=1)
    for lo, hi in ((0, 30), (60, 100), (50, 50)):
        add(src, qmin=lo, qmax=hi)
        add(src, qmin=lo, qmax=hi, target_size=3000, pass_=8)
    add(src, target_size=1, pass_=10)
    add(src, target_size=1 << 20, pass_=10)
    add(src, target_PSNR=99.0, pass_=10)
    add(src, target_PSNR=30.0, target_size=2500, pass_=5)      # the size wins
    for v in (1, 50, 75, 93, 94, 99, 100):
        add(src, partition_limit=v)
        add(src, partition_limit=v, low_memory=1, pass_=2)
    for m in (0, 4):
        add(src, preprocessing=1, method=m)
        add(src, preprocessing=1, method=m, segments=2, quality=20.0)
    for q in (0.0, 10.0, 50.0, 75.0, 95.0, 100.0):
        add(src, emulate_jpeg_size=1, quality=q)
        add(src, emulate_jpeg_size=1, quality=q, segments=1, method=2)
    for p in (0, 1, 2, 3):
        add(src, partitions=p, method=2)
        add(src, partitions=p, method=1, segments=1)
        add(src, partitions=p, method=4, low_memory=1)

for src in sources:      # every size: one macroblock, flat pictures, noise
    if src == BIG:
        continue
    add(src, autofilter=1)
    add(src, partitions=3, low_memory=1)
    add(src, partitions=3, method=0, autofilter=1, pass_=2)
    add(src, target_size=400, pass_=6)
    add(src, target_PSNR=38.0, pass_=6, method=1)
    add(src, preprocessing=1, emulate_jpeg_size=1, segments=4, pass_=2)

for s in ({}, dict(pass_=2), dict(autofilter=1), dict(partitions=3, method=2), dict(preprocessing=1), dict(low_memory=1, method=3),
          dict(low_memory=1, partitions=1), dict(target_size=30000, pass_=5), dict(method=0, pass_=3), dict(method=0, target_PSNR=38.0, pass_=4),
          dict(emulate_jpeg_size=1), dict(partition_limit=60)):
    add(BIG, **s)

r = np.random.default_rng(20261224)
small = [s for s in sources if s != BIG]
while len(rows) < 1500:
    s = dict(quality=float(r.integers(0, 101)), method=int(r.integers(0, 7)))
    choice = {
        "segments": lambda: int(r.integers(1, 5)), "sns_strength": lambda: int(r.integers(0, 101)), "filter_strength": lambda: int(r.integers(0, 101)),
        "filter_sharpness": lambda: int(r.integers(0, 8)), "filter_type": lambda: int(r.integers(0, 2)), "autofilter": lambda: int(r.integers(0, 2)),
        "pass_": lambda: int(r.integers(1, 7)), "preprocessing": lambda: 1, "partitions": lambda: int(r.integers(0, 4)),
        "partition_limit": lambda: int(r.integers(0, 101)), "emulate_jpeg_size": lambda: 1, "low_memory": lambda: 1,
        "target_size": lambda: int(r.integers(100, 12000)), "target_PSNR": lambda: float(r.integers(25, 50))}
    for name, draw in choice.items():
        rare = name in ("target_size", "target_PSNR", "emulate_jpeg_size", "preprocessing", "low_memory", "partition_limit")
        if r.random() < (0.25 if rare else 0.5):
            s[name] = draw()
    if r.random() < 0.15:
        a, b = sorted(int(v) for v in r.integers(0, 101, 2))
        s["qmin"], s["qmax"] = a, b
    add(small[int(r.integers(0, len(small)))], **s)

with open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n") as f:
    for row in rows:
        f.write("\t".join(str(x) for x in row) + "\n")
print(len(rows), "cases,", len({row[5] for row in rows}), "different files,", os.path.getsize(os.path.join(OUT, "manifest.tsv")), "bytes")

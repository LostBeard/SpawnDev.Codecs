"""Fixtures for GDeflateCompressorGpu: what Microsoft's reference (gdeflate_reference.py) makes of the same data at levels 0 to 12.

Writes SpawnDev.Codecs.Demo.Shared/TestData/GDeflate/levels.tsv: group, data, level, length and SHA-256 of the whole stream.
The data are texts that fixture_data.py explains; the test puts them together in the same way. The reference decodes every stream here.

Usage: py -3.13 -P make_gdeflate_level_fixtures.py
"""
import hashlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gdeflate_reference as ref  # noqa: E402
from fixture_data import build, photo, text  # noqa: E402

OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "GDeflate", "levels.tsv"))
rows, cache, seen = [], {}, set()


def add(group, spec, levels=range(13)):
    if spec not in cache:
        cache[spec] = build(spec)
    raw = cache[spec]
    for level in levels:
        if (spec, level) in seen:
            continue
        seen.add((spec, level))
        out = ref.encode(raw, level)
        assert ref.decode(out, len(raw)) == raw, (spec, level)
        rows.append((group, spec, level, len(out), hashlib.sha256(out).hexdigest()))


# every level on every kind of data
for spec in ("t0,60000", "p0,60000", "n1,65536,256", "n5,40000,3", "z0,65536", "t0,20000+n7,15000,256+z0,9000+p0,20000+c30000,3000+n9,8000,3+t100,4000",
             "t0,60000+p0,60000+n3,30000,5+z9,50000", "t0,1000+c1000,64536", "n11,2000,256+c2000,63536"):
    add("levels", spec)

# short tiles: the last four bytes of a tile are in no table, and a tile of less than five has none; a tile of one byte behind a full one
for n in range(1, 13):
    add("short", f"z0,{n}", (1, 5, 8, 12))
    add("short", f"t0,{n}", (1, 6, 9, 12))
for n in (16, 17, 40, 100, 300):
    add("short", f"t500,{n}", (0, 1, 4, 5, 7, 8, 11, 12))
    add("short", f"n{n},{n},2", (2, 3, 6, 7, 9, 10, 12))
for n in (65535, 65536, 65537, 65541, 131072):
    add("short", f"n{n},{n},7", (0, 3, 5, 9))
    add("short", f"n{n},{n},256", (0, 2, 7, 12))

# runs and periods: matches as long as a tile, which are written as one
for period in (1, 2, 3, 4, 5, 7, 8, 16, 31, 100, 257, 258, 259, 1000, 32768, 40000):
    if period <= 4:
        spec = f"n{period},{period},256+c{period},{65536 - period}"
    else:
        spec = f"n{period},{period},256+c{period},{min(65536 - period, 30000)}+t0,500"
    add("runs", spec, (1, 4, 5, 7, 8, 10, 12))
for a, b in ((257, 3), (258, 3), (259, 3), (300, 7), (5000, 1)):
    add("runs", "+".join(f"z{k % 256},{a}+n{k},{b},256" for k in range(1, min(40, 60000 // a))), (1, 3, 6, 7, 8, 9, 11, 12))

# data that change: the reference ends a block where they do
for spec in ("t0,12000+n1,12000,256+t12000,12000+n2,12000,4+p0,17536", "n1,10500,256+t0,10500+z0,10500+p0,10500+n2,10500,3+t20000,13036", "p0,30000+t0,35536", "t0,33000+p0,32536",
             "n3,20000,16+n4,20000,200+n5,25536,16", "t0,30000+n8,10400,256+t30000,25136", "z0,30000+t0,35536", "n9,65536,40", "t0,60000+t0,60000+p0,60000+t0,60000"):
    add("blocks", spec)

# few values: many matches at every position
for values in (2, 3, 4, 6, 10):
    add("matches", f"n{values},50000,{values}", (4, 7, 8, 9, 10, 11, 12))
add("matches", "+".join(f"t{k * 37},{40 + k % 50}" for k in range(700)), (4, 7, 8, 9, 10, 11, 12))

# mixtures
r = random.Random(113)
for k in range(110):
    parts, n, want = [], 0, r.choice([200, 3000, 20000, 65536, 65536, 90000])
    while n < want:
        kind = r.choice("tttppnzcc")
        size = min(want - n, int(2 ** r.uniform(0, 16)))
        if kind in "tp":
            source = len(text if kind == "t" else photo)
            size = min(size, source)
            parts.append(f"{kind}{r.randrange(source - size + 1)},{size}")
        elif kind == "n":
            parts.append(f"n{r.randrange(1 << 30)},{size},{r.choice([2, 3, 5, 17, 100, 256, 256])}")
        elif kind == "z":
            parts.append(f"z{r.choice([0, 0, 255, 65])},{size}")
        elif n:
            parts.append(f"c{min(n, max(1, int(2 ** r.uniform(0, 16))))},{size}")
        else:
            continue
        n += size
    add("mixtures", "+".join(parts), r.sample(range(1, 13), 4))

# more than a wave of the tests
add("large", "+".join(f"t{k * 300},30000+p{k * 200},20000+n{k},9000,{3 + k * 5}+c{40000 + k},8000" for k in range(30)), (1, 4, 6, 7, 8, 9, 12))

with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    for row in rows:
        f.write("\t".join(map(str, row)) + "\n")
groups = {}
for row in rows:
    groups[row[0]] = groups.get(row[0], 0) + 1
print(len(rows), "rows", groups, os.path.getsize(OUT), "bytes")

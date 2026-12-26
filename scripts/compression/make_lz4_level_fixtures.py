"""Fixtures for Lz4FrameCompressorGpu's levels, block sizes and linked blocks: what liblz4 1.10.0 (lz4_reference.py) makes of the same data.

Writes SpawnDev.Codecs.Demo.Shared/TestData/Lz4/levels.tsv: group, data (fixture_data.py), level (below 0: acceleration), block size's number, linked, for decompression
speed, block checksum, content checksum, content size, length and SHA-256.

Usage: py -3.13 -P make_lz4_level_fixtures.py
"""
import hashlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lz4_reference as ref  # noqa: E402
from fixture_data import build  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Lz4", "levels.tsv")
assert ref.version() == "1.10.0", ref.version()
cache, rows, seen = {}, [], set()


def data_of(spec):
    if spec not in cache:
        cache[spec] = build(spec)
    return cache[spec]


def add(group, spec, level, size=4, linked=0, favor=0, block_checksum=0, content_checksum=0, content_size=1):
    assert all(type(v) is int for v in (level, size, linked, favor, block_checksum, content_checksum, content_size))
    d = data_of(spec)
    # what liblz4 makes the same of
    while size > 4 and len(d) <= 1 << (6 + 2 * size):
        size -= 1
    if len(d) <= 1 << (8 + 2 * size):
        linked = 0
    key = (spec, level, size, linked, favor, block_checksum, content_checksum, content_size)
    if key in seen:
        return
    seen.add(key)
    out = ref.frame(d, level, size, bool(linked), bool(block_checksum), bool(content_checksum), bool(content_size), bool(favor))
    assert ref.unframe(out, len(d)) == d
    rows.append((group, spec, level, size, linked, favor, block_checksum, content_checksum, content_size, len(out), hashlib.sha256(out).hexdigest()))


random.seed(109)
LEVELS = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
FORMS = [(4, 0), (4, 1), (5, 0), (5, 1)]


def everywhere(group, spec, levels=LEVELS, forms=FORMS):
    for level in levels:
        for size, linked in forms:
            for favor in ((0, 1) if level >= 10 else (0,)):
                add(group, spec, level, size, linked, favor)


# sizes at which something changes: nothing, too short to be searched, the smallest block that is, the end of a block
for n in (0, 1, 4, 5, 11, 12, 13, 14, 20, 64):
    for level in LEVELS:
        add("sizes", f"t1300,{n}", level)
        add("sizes", f"z7,{n}", level)
for n in (4095, 4096, 4097, 8192, 8197, 65535, 65536):
    for level in LEVELS:
        add("sizes", f"t0,40000+p0,{n - 40000}" if n > 40000 else f"t2000,{n}", level, favor=int(level >= 10 and n % 2))
# a last block of a few bytes: levels 10 to 12 search one of 12, the others do not
for tail in (1, 5, 11, 12, 13, 14, 40):
    for level in LEVELS:
        for linked in (0, 1):
            add("sizes", f"t0,60000+p0,5536+t300,{tail}", level, 4, linked)

TEXT = "t0,60000+p0,60000+t30000,30000+p90000,8000"
MIXED = "t0,30000+n7,50000,256+t10000,50000+z0,70000+n9,2000,256+t5000,35000+n11,30000,4+n13,90000,256+t0,20000+c100000,3000"
everywhere("levels", TEXT)
everywhere("levels", MIXED)
everywhere("levels", "p0,60000+c30000,4000+p60000,38000+n5,7000,3")
everywhere("levels", "n1,200000,256", LEVELS, [(4, 1), (5, 0)])
everywhere("levels", "n3,70000,256+t0,60000+n4,140000,256+c140000,140000", [0, 2, 3, 9, 10, 12])
everywhere("levels", "n5,90000,4", [0, 2, 3, 6, 9, 10])
# runs and periods: long matches, chains of thousands of candidates, repeats that end and begin again out of step
everywhere("repeats", "z0,300000", LEVELS)
everywhere("repeats", "n1,3,256+c3,199997", LEVELS)
everywhere("repeats", "n2,1000,256+c1000,150000+n3,777,256+c1777,1000+c1000,99000", LEVELS)
everywhere("repeats", "n4,4,256+c4,40000+n5,500,256+c40500,3+c4,39000+t0,3000+c4,2+z9,5000+n6,40,256+z9,30000+n7,9,256+c3,9000", LEVELS)
everywhere("repeats", "n8,30,256+z1,20+n9,7,256+c57,120000+n10,300,256+c50357,70000", [2, 3, 5, 9, 10, 11, 12])
everywhere("repeats", "t0,300+c150,70000+z32,17+c70017,70000+t0,300", [0, 2, 3, 9, 10, 11, 12])
# the farthest match is 65535 bytes away
for distance in (65534, 65535, 65536):
    for level in LEVELS:
        for linked in (0, 1):
            add("reach", f"n21,30000,256+t7000,40+n22,{distance - 40},256+c{distance},40+n23,30000,256", level, 5, linked)
            add("reach", f"n24,40000,256+t9000,100+n25,{distance - 100},256+c{distance},100+n26,500,256", level, 4, linked)
# accelerations with the table of larger blocks
for level in (-1, -2, -7, -30, -1000, -65536):
    for size, linked in FORMS[1:]:
        add("fast", TEXT, level, size, linked)
        add("fast", MIXED, level, size, linked)
# the frame's own settings
for k in range(60):
    add("frames", random.choice((TEXT, MIXED, "t0,5000", "n1,200000,256", "")), random.choice(LEVELS + [-3]), random.choice((4, 5, 6)), random.randint(0, 1), random.randint(0, 1), random.randint(0, 1),
        random.randint(0, 1), random.randint(0, 1))
# large blocks, and more than one wave (8 MB, 4 MB in a browser)
PAGE = "t0,60000+p0,90000+n31,25000,256+t20000,30000+z3,40000+n32,5000,20"
BIG = PAGE + "+c250000,1100000+n33,1500000,256+c1600000,900000"
HUGE = BIG + "+n34,300000,256+" + PAGE + "+c3900000,3000000+z0,1000000+" + PAGE + "+c2000000,900000"
for level in LEVELS:
    for size, linked in ((6, 0), (6, 1), (7, 0), (4, 1)):
        for favor in ((0, 1) if level >= 10 else (0,)):
            add("big", BIG, level, size, linked, favor, block_checksum=level & 1, content_checksum=int(size == 7))
for level in (0, 2, 3, 9, 10, 12):
    for size, linked in ((4, 1), (6, 0), (7, 0), (7, 1)):
        add("huge", HUGE, level, size, linked, int(level >= 10 and size == 6), 1)

with open(OUT, "w", newline="\n") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
print(len(rows), "rows;", ", ".join(f"{g} {sum(r[0] == g for r in rows)}" for g in dict.fromkeys(r[0] for r in rows)), ";", {k: len(v) for k, v in cache.items() if len(v) > 1e6}.values())

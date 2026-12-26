"""Fixtures for Lz4FrameCompressorGpu's dictionaries and its blocks without a frame: what liblz4 1.10.0 (lz4_reference.py) makes of the same data.

Writes SpawnDev.Codecs.Demo.Shared/TestData/Lz4/blocks.tsv: group, "frame" or "block", data and dictionary (fixture_data.py; "-": none), level (below 0: acceleration), block size's
number, linked, for decompression speed, the dictionary's number, length and SHA-256.

Usage: py -3.13 -P make_lz4_block_fixtures.py
"""
import hashlib
import os
import random
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lz4_reference as ref  # noqa: E402
from fixture_data import build  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Lz4", "blocks.tsv")
assert ref.version() == "1.10.0", ref.version()
cache, rows, seen = {}, [], set()


def data_of(spec):
    if spec not in cache:
        cache[spec] = build("" if spec == "-" else spec)
    return cache[spec]


def frame(group, spec, dictionary, level, size=4, linked=0, favor=0, number=0):
    d, dic = data_of(spec), data_of(dictionary)
    while size > 4 and len(d) <= 1 << (6 + 2 * size):
        size -= 1
    if len(d) <= 1 << (8 + 2 * size):
        linked = 0
    favor = favor if level >= 10 else 0
    key = ("frame", spec, dictionary, level, size, linked, favor, number)
    if key in seen:
        return
    seen.add(key)
    out = ref.frame(d, level, size, bool(linked), favor_dec_speed=bool(favor), dictionary=dic, dict_id=number)
    assert ref.unframe(out, len(d), dic) == d
    rows.append((group,) + key[:1] + key[1:] + (len(out), hashlib.sha256(out).hexdigest()))


def block(group, spec, dictionary, level, favor=0):
    d, dic = data_of(spec), data_of(dictionary)
    favor = favor if level >= 10 else 0
    key = ("block", spec, dictionary, level, 0, 0, favor, 0)
    if key in seen:
        return
    seen.add(key)
    out = ref.block(d, level, bool(favor), dictionary=dic)
    assert ref.unblock(out, len(d), dic) == d
    rows.append((group,) + key + (len(out), hashlib.sha256(out).hexdigest()))


random.seed(111)
LEVELS = [0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]
FAST = [-1, -9, -200]

# Dictionaries: shorter than anything that can be found, around the sizes at which a table takes something, runs and periods, 64 KB and more than that.
DICTIONARIES = ["t0,3", "t0,4", "t0,7", "t0,8", "t0,9", "t0,100", "t0,20000", "z0,5000", "t0,60000+p0,5535", "t0,60000+p0,5536", "p0,50000+t0,50000", "t0,3000+z0,3000", "n9,3,256+c3,30000",
                "t500,3000+n9,5,256+c5,95"]
# Data: too short, up to and from 4 KB on (LZ4 does it in another way), runs and periods that go on from the dictionary, blocks that are stored, more than one block.
SMALL = ["t0,1", "t0,12", "t0,13", "t1000,900+t30000,700+t0,40+n1,30,256+t18000,2000", "n9,5,256+c5,200+t700,50", "z0,4096", "n9,3,256+c3,4000", "t20000,4096", "p300,2500"]
LARGE = ["z0,4097", "z0,9000+t0,300", "n9,3,256+c3,9000", "t20000,4097", "t0,60000+p0,3000+t20000,3000", "t0,30000+p0,3000+t20000,40000+t100,30000+p2000,3000+t5000,50000", "p0,66000+z0,4000",
         "n9,3,256+c3,65533+n9,3,256+c3,70000", "n3,70000,256+t0,60000+n4,20000,256+p0,50000"]
for number, dictionary in enumerate(DICTIONARIES):
    for spec in SMALL + LARGE:
        long = spec in LARGE[4:]
        for level in random.sample(LEVELS[:2] + FAST, 2) + random.sample(LEVELS[2:9], 2) + random.sample(LEVELS[9:], 2):
            frame("frames", spec, dictionary, level, random.choice((4, 5)), random.randint(0, 1), random.randint(0, 1), random.choice((0, number + 1, 0xFFFFFFF0 + number)))
        for level in random.sample(LEVELS[:2] + FAST, 1) + random.sample(LEVELS[2:9], 1) + random.sample(LEVELS[9:], 1 if long else 2):
            block("dictionaries", spec, dictionary, level, random.randint(0, 1))
# every level with the ones that mean most
for level in LEVELS + FAST:
    for favor in ((0, 1) if level >= 10 else (0,)):
        for dictionary in ("t0,60000+p0,5536", "t0,20000"):
            for spec in (SMALL[3], LARGE[4], LARGE[5]):
                frame("frames", spec, dictionary, level, 4, 0, favor)
                frame("frames", spec, dictionary, level, 4, 1, favor)
                block("dictionaries", spec, dictionary, level, favor)
# a number without a dictionary is written as well
frame("frames", "t0,5000", "-", 0, number=77)
frame("frames", "", "t0,20000", 9, number=5)

# blocks without a frame and without a dictionary: any length
TEXT = "t0,60000+p0,60000+t30000,30000+p90000,8000"
MIXED = "t0,60000+n3,100000,256+c100000,90000+p0,50000+z0,40000+t100,3000"
for level in LEVELS + FAST:
    for favor in ((0, 1) if level >= 10 else (0,)):
        for spec in ("t0,1", "z5,12", "z5,13", "t0,5000", TEXT, MIXED, "n5,70000,256+t0,3000", "z0,300000", "n1,3,256+c3,199997"):
            block("blocks", spec, "-", level, favor)
for n in (4, 11, 14, 65535, 65536, 65537, 65546, 65547, 65548, 131072):     # LZ4_64Klimit; the ends of waves
    for level in (0, 2, 3, 9, 10, 12):
        block("blocks", f"p0,{n}" if n < 90000 else f"p0,90000+t0,{n - 90000}", "-", level)
block("blocks", "", "-", 0)
block("blocks", "", "-", 9)
# more than one wave: matches, literals and noise over their ends
PAGE = "t0,60000+p0,90000+n31,25000,256+t20000,30000+z3,40000+n32,5000,20"
BIG = PAGE + "+c250000,1100000+n33,1500000,256+c1600000,900000"
HUGE = BIG + "+n34,300000,256+" + PAGE + "+c3900000,3000000+z0,1000000+" + PAGE + "+c2000000,900000+n35,6000000,256+" + PAGE
for level in LEVELS:
    block("big", BIG, "-", level, level & 1)
    block("big", BIG, "t0,60000+p0,5536", level, level & 1)
for level in (0, 2, 3, 9, 12):
    block("huge", HUGE, "-", level, 1)
frame("huge", BIG, "t0,60000+p0,5536", 9, 4, 1, 0, 9)
frame("huge", BIG, "t0,60000+p0,5536", 12, 6, 0)
frame("huge", BIG, "t0,60000+p0,5536", 0, 6, 0)
# matches and searches that go on far behind the end of a small wave: runs, periods short and long, copies, and what comes behind them
WAVES = ["z0,400000", "t0,60000+z0,300000+t100,40000", "n9,3,256+c3,400000", "p0,60000+n1,10000,256+c70000,200000", "t0,50000+p0,50000+n3,70000,256+t20000,30000",
         "n9,7,256+c7,131072+n8,1,256+c7,140000", "n9,1000,3+c1000,300000+t0,20", "z0,700+n9,300,256+z0,9+c1009,280000", "n1,65500,256+c65500,140000",
         "t0,60000+n3,5,256+c5,8000+c30000,130000", "t0,60000+z7,5000+n2,1,256+z7,90000+n2,2,256+z7,120000+t0,3000", "n9,300,256+c300,65400+n4,3,256+c303,90000+c65535,90000"]
for number, spec in enumerate(WAVES):
    for level in LEVELS[2:]:
        block("waves", spec, "-", level, level & 1)
    for level in (3 + number % 6, 9, 10 + number % 3):
        block("waves", spec, DICTIONARIES[number], level, number & 1)

with open(OUT, "w", newline="\n") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
print(len(rows), "rows;", ", ".join(f"{g} {sum(r[0] == g for r in rows)}" for g in dict.fromkeys(r[0] for r in rows)), ";", {len(v) for v in cache.values() if len(v) > 1e6})

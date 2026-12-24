"""Fixtures for Lz4FrameDecompressorGpu: frames with dictionaries and blocks without a frame, written by liblz4 1.10.0 (lz4_reference.py).

Writes SpawnDev.Codecs.Demo.Shared/TestData/Lz4Dec/dictionary.bin, the files one after the other, and dictionary.tsv: kind (frame, block), data and dictionary (fixture_data.py), the
dictionary's number (0: the frame names none), where the file begins and its length.

Usage: py -3.13 -P make_lz4_dictionary_fixtures.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lz4_reference as ref  # noqa: E402
from fixture_data import build  # noqa: E402

OUT = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Lz4Dec")
assert ref.version() == "1.10.0", ref.version()
rows, files = [], bytearray()


def add(kind, data, dictionary, number, out):
    raw, d = build(data), build(dictionary)
    back = ref.unblock(out, len(raw), d) if kind == "block" else ref.unframe(out, len(raw), d)
    assert back == raw, (kind, data, dictionary)
    rows.append((kind, data, dictionary, number, len(files), len(out)))
    files.extend(out)


# the data are found in the dictionary, at its very start and end as well; its last bytes go on in the data; it is longer than the 64 KB that count
MESSAGE = "t1000,900+t30000,700+t0,40+n1,30,256+t18000,2000"
for dictionary in ("t0,4", "t0,100", "t0,20000", "t0,60000+p0,5535", "t0,60000+p0,5536", "p0,50000+t0,50000"):
    for level in (0, 3, 10):
        add("block", MESSAGE, dictionary, 0, ref.block(build(MESSAGE), level, dictionary=build(dictionary)))
        add("frame", MESSAGE, dictionary, 7 + level, ref.frame(build(MESSAGE), level, dictionary=build(dictionary), dict_id=7 + level))
for level in (0, 2, 9, 12):
    d = "t500,3000+n9,5,256+c5,95"
    add("block", "n9,5,256+c5,200+t700,50", d, 0, ref.block(build("n9,5,256+c5,200+t700,50"), level, dictionary=build(d)))
    add("frame", "n9,5,256+c5,200+t700,50", d, 0, ref.frame(build("n9,5,256+c5,200+t700,50"), level, dictionary=build(d)))
# several blocks: each of its own has the dictionary before it, of linked ones only the first
LONG = "t0,30000+p0,3000+t20000,20000+t100,30000+p2000,3000+t5000,50000"
for level in (0, 10):
    for linked in (False, True):
        add("frame", LONG, "t0,60000", 0xFFFFFFFF, ref.frame(build(LONG), level, linked=linked, block_checksum=True, content_checksum=True, dictionary=build("t0,60000"), dict_id=0xFFFFFFFF))
# blocks without a frame and without a dictionary
for data in ("", "t0,1", "z5,12", "z5,13", "t0,5000", "t0,60000+t30000,30000+z9,200000+t0,60000", "z0,700000", "n5,3000,256"):
    for level in (0, 9):
        add("block", data, "", 0, ref.block(build(data), level))

open(os.path.join(OUT, "dictionary.bin"), "wb").write(files)
with open(os.path.join(OUT, "dictionary.tsv"), "w", newline="\n") as f:
    for r in rows:
        f.write("\t".join(map(str, r)) + "\n")
print(len(rows), "files,", len(files), "bytes")

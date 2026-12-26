"""Data for the fixtures of the compressors, from a text of pieces joined by "+"; the tests (ZlibData) put them together in the same way:

  t<offset>,<length>          bytes of TestData/Zlib/text.bin.gz
  p<offset>,<length>          bytes of TestData/Zlib/photo.bin.gz
  n<seed>,<length>,<values>   noise of so many values (x = 1664525 x + 1013904223; the highest byte modulo values)
  z<value>,<length>           one byte again and again
  c<distance>,<length>        a copy from so far back
"""
import gzip
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SOURCES = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Zlib"))
text, photo = (gzip.open(os.path.join(SOURCES, name + ".bin.gz")).read() for name in ("text", "photo"))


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

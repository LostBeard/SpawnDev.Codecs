#!/usr/bin/env python3
"""
Generates SpawnDev.Codecs.Demo.Shared/TestData/AvifSato/expressions.gz: random sample transforms ('sato' items) computed by libavif 1.4.2 (avifImageApplyOperations).

Every number is little endian: SAMPLES (int32), three inputs' depths (3 x int32), their samples (uint16), the number of cases (int32), and for each case its output depth and its number of
tokens (2 x uint8), the tokens (type uint8, constant int32) and the results (SAMPLES x uint16).

A result is cut to the output's depth, which would hide most of its 32 bits: each expression comes twice, with its low 16 bits (AND 65535) and with the others (/ 65536 + 32768).

Run:   python -I scripts/images/make_avif_sato_fixtures.py <avif_sato_ref.dll>        (the DLL: see avif_sato_ref.c; nothing but Python's own modules is needed)
"""
import ctypes
import gzip
import os
import random
import struct
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "AvifSato")
SAMPLES, DEPTHS = 48, (8, 10, 12)
CONSTANT, UNARY, BINARY = 0, range(64, 68), range(128, 138)
SUM, QUOTIENT, AND = 128, 131, 132
EDGES = [0, 1, -1, 2, -2, 3, 7, 16, 31, 32, 255, 256, -128, 4095, 32767, 32768, 46340, 46341, -46341, 65535, 65536, -65536, 2 ** 30, 2 ** 31 - 1, -2 ** 31, -2 ** 31 + 1]
r = random.Random(20261224)


def expression(size):
    """Tokens that leave one value."""
    if size <= 1:
        return [(r.randrange(1, 4), 0)] if r.random() < .6 else [(CONSTANT, r.choice(EDGES) if r.random() < .8 else r.randrange(-2 ** 31, 2 ** 31))]
    if r.random() < .25:
        return expression(size - 1) + [(r.choice(UNARY), 0)]
    left = r.randrange(1, size)
    return expression(left) + expression(size - left) + [(r.choice(BINARY), 0)]


def main():
    ref = ctypes.CDLL(os.path.abspath(sys.argv[1]))
    inputs = []
    for d in DEPTHS:
        inputs += [0, 1, 2, (1 << d) - 1, (1 << d) - 2, 1 << (d - 1)] + [r.randrange(1 << d) for _ in range(SAMPLES - 6)]
    a, depths, out = (ctypes.c_uint16 * len(inputs))(*inputs), (ctypes.c_int * 3)(*DEPTHS), (ctypes.c_uint16 * SAMPLES)()
    cases = [(16, [(0, 256), (1, 0), (130, 0), (2, 0), (133, 0)]), (16, [(0, 16), (3, 0), (130, 0), (1, 0), (0, 16), (131, 0), (128, 0)]),   # libavif's three recipes
             (16, [(0, 16), (3, 0), (130, 0), (1, 0), (128, 0), (0, 128), (129, 0)]), (8, [(3, 0)]), (10, [(1, 0)]), (12, [(2, 0), (0, 4), (130, 0)]), (8, [(0, 77)])]
    for op in BINARY:   # every operator with every pair of edges
        for left in EDGES[::2] if op != 135 else EDGES:
            for right in r.sample(EDGES, 4):
                cases.append((0, [(CONSTANT, left), (CONSTANT, right), (op, 0)]))
    for op in UNARY:
        cases += [(0, [(CONSTANT, e), (op, 0)]) for e in EDGES]
    for size in list(range(2, 12)) * 12 + [60, 90, 120]:
        cases.append((0, expression(size)))
    lines = []
    for depth, tokens in cases:
        lines += [(depth, tokens)] if depth else [(16, tokens + [(0, 65535), (AND, 0)]), (16, tokens + [(0, 65536), (QUOTIENT, 0), (0, 32768), (SUM, 0)])]
    data = struct.pack("<4i", SAMPLES, *DEPTHS) + struct.pack(f"<{len(inputs)}H", *inputs) + struct.pack("<i", len(lines))
    seen = set()
    for depth, tokens in lines:
        assert len(tokens) < 256
        e = ref.ref_sato(a, depths, SAMPLES, bytes(t for t, _ in tokens), (ctypes.c_int32 * len(tokens))(*[c for _, c in tokens]), len(tokens), depth, out)
        if e != 0:
            sys.exit(f"libavif refuses {tokens}: {e}")
        data += struct.pack("<2B", depth, len(tokens)) + b"".join(struct.pack("<Bi", t, c) for t, c in tokens) + bytes(out)
        seen.update(out)
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "expressions.gz"), "wb") as f:
        f.write(gzip.compress(data, 9, mtime=0))
    print(f"{len(lines)} cases, {len(data)} bytes, {len(seen)} different values")


main()

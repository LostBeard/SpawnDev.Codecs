"""Fixtures for Bc7EncodeOptions: what bc7enc (bc7enc_rdo's version, MIT or public domain) writes, for BcnEncoderGpu to match bit for bit.

Usage: py -3.13 -P make_bc7_fixtures.py [bcref.dll]                    (bcref/build.bat builds it)
       py -3.13 -P make_bc7_fixtures.py check <folder> [bcref.dll]     compares the blocks that the tests wrote (CODECS_DUMP_DIR, its folder bcn); exit 0 = all right

Writes TestData/BcnEnc/bc7.tsv, a line a case: width and height of the piece of levels.rgba.gz that is coded (its upper left corner; not always whole blocks), its alphas (opaque: all
255; mixed: 255 in every second block; alpha: as they are), the settings in the order of COLUMNS, and the SHA-256 of the blocks (the first 16 bytes).
"""
import ctypes
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_rgbcx_fixtures as levels  # noqa: E402

DEFAULTS = dict(modes=1 << 1 | 1 << 5 | 1 << 6 | 1 << 7, partitions=64, uber=0, perceptual=1, squares=1, filter=1, force=0, fewer=0, plain=0, w0=128, w1=64, w2=16, w3=32,
                last=1.0, m1=1.0, m5=1.0, m6=1.0, m7=1.0, simple=1.0)
COLUMNS = list(DEFAULTS)
LINEAR = dict(perceptual=0, w0=1, w1=1, w2=1, w3=1)
# how bc7enc_rdo sets it up for blocks that compress well
COMPACT = dict(LINEAR, filter=0, simple=.9999, fewer=1, last=1.3)


class Reference:
    def __init__(self, path):
        self.dll = ctypes.CDLL(path)
        self.dll.bc_init(0)
        self.dll.bc7_blocks.restype = None

    def encode(self, p, settings):
        b, values = levels.blocks_of(p), [settings[c] for c in COLUMNS]
        out, ints, floats = np.zeros((len(b), 16), np.uint8), np.array(values[:13], np.int32), np.array(values[13:], np.float32)
        self.dll.bc7_blocks(*(ctypes.c_void_p(a.ctypes.data) for a in (ints, floats, b, out)), len(b))
        return out


def piece(picture, w, h, kind):
    p = picture[:h, :w].copy()
    if kind == "opaque":
        p[..., 3] = 255
    elif kind == "mixed":
        y, x = np.mgrid[:h, :w]
        p[(x // 4 + y // 4) % 2 == 0, 3] = 255
    return p


def cases():
    whole, part, tiny = (levels.SIDE, levels.SIDE), (126, 127), (30, 18)
    for uber in range(5):
        for kind in ("opaque", "alpha"):
            for base in ({}, LINEAR):
                yield (*(whole if uber < 3 else part), kind, dict(base, uber=uber))
    one = [dict(squares=0), dict(filter=0), dict(force=1), dict(fewer=1), dict(plain=1), dict(last=1.3), dict(simple=.9999), dict(simple=.5), dict(simple=2.5),
           dict(m1=.8), dict(m5=.7), dict(m6=.4), dict(m7=1.5), dict(w0=300, w1=512, w2=7, w3=0), dict(w0=0, w1=1, w2=512, w3=512)]
    one += [dict(partitions=n) for n in (0, 1, 2, 13, 14, 15, 34, 35, 36, 63)]
    one += [dict(modes=sum(1 << m for m in modes)) for modes in ((6,), (1, 5), (1, 7), (1, 6), (5, 6), (6, 7), (1, 5, 7), (1, 5, 6), (1, 6, 7), (5, 6, 7))]
    one += [dict(modes=1 << 5, force=1), dict(modes=1 << 7, force=1), dict(modes=1 << 5 | 1 << 7, force=1)]
    for k, settings in enumerate(one):
        yield (*part, "mixed", settings)
        yield (*part, "mixed", dict(LINEAR, uber=k % 5) | settings if "w0" not in settings else dict(settings, perceptual=0, uber=k % 5))
    for uber in (0, 4):
        yield (*part, "opaque", dict(COMPACT, uber=uber, m6=.4))
        yield (*part, "alpha", dict(COMPACT, uber=uber, m5=.7, m6=.6))
    rng = np.random.default_rng(0xBC7)
    for k in range(40):
        s = dict(LINEAR) if rng.random() < .5 else {}
        s |= dict(uber=int(rng.integers(0, 5)), squares=int(rng.random() < .8), filter=int(rng.random() < .7), fewer=int(rng.random() < .3), plain=int(rng.random() < .3),
                  partitions=int(rng.integers(0, 65)), last=float(rng.choice([1, 1.3, .75])), simple=float(rng.choice([1, .9999, .9])))
        s |= {m: float(rng.choice([1, 1, .3, .75, 1.7])) for m in ("m1", "m5", "m6", "m7")}
        yield (*(part if k % 4 else tiny), ("mixed", "opaque", "alpha")[k % 3], s)


def rows():
    picture = levels.picture()
    for w, h, kind, settings in cases():
        s = DEFAULTS | settings
        yield [str(w), str(h), kind] + [str(s[c]) if i < 13 else str(np.float32(s[c])) for i, c in enumerate(COLUMNS)], piece(picture, w, h, kind), s


def main():
    checking = len(sys.argv) > 2 and sys.argv[1] == "check"
    dll = sys.argv[3 if checking else 1:]
    ref = Reference(dll[0] if dll else "D:/users/tj/Projects/_refs/bcref/bcref.dll")
    lines, seen, bad = [], 0, 0
    for k, (row, p, s) in enumerate(rows()):
        blocks = ref.encode(p, s)
        lines.append("\t".join(row + [hashlib.sha256(blocks.tobytes()).hexdigest()[:32]]))
        path = os.path.join(sys.argv[2], f"bc7_{k}.bin") if checking else None
        if path and os.path.exists(path):
            seen += 1
            ours = np.fromfile(path, np.uint8).reshape(-1, 16)
            wrong = np.nonzero((ours != blocks).any(1))[0]
            if len(wrong):
                bad += 1
                j = wrong[0]
                print(f"bc7_{k} {' '.join(row)}: {len(wrong)} of {len(ours)} blocks, first {j}: {ours[j].tobytes().hex()}, bc7enc {blocks[j].tobytes().hex()}, "
                      f"pixels {levels.blocks_of(p)[j].tolist()}")
    if checking:
        print(f"{seen} cases, {bad} wrong")
        sys.exit(1 if bad or not seen else 0)
    with open(os.path.join(levels.DATA, "BcnEnc", "bc7.tsv"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines), "cases")


if __name__ == "__main__":
    main()

"""Fixtures for Bc7AllModesEncodeOptions: what bc7e (Binomial LLC, Apache 2.0, in bc7enc_rdo) writes, for BcnEncoderGpu to match bit for bit.

Usage: py -3.13 -P make_bc7e_fixtures.py [bcref.dll]                    (bcref/build.bat builds it)
       py -3.13 -P make_bc7e_fixtures.py check <folder> [bcref.dll]     compares the blocks that the tests wrote (CODECS_DUMP_DIR, its folder bcn); exit 0 = all right

Writes TestData/BcnEnc/bc7e.tsv, a line a case: width and height of the piece of levels.rgba.gz that is coded (its upper left corner; not always whole blocks), its alphas (as in
make_bc7_fixtures.py), the preset (0 to 6, or -), bc7e's settings in the order of COLUMNS, and the SHA-256 of the blocks (the first 16 bytes).
"""
import ctypes
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_bc7_fixtures as bc7enc  # noqa: E402
import make_rgbcx_fixtures as levels  # noqa: E402

# the order of put_params in bcref/bcref.cpp
COLUMNS = ([f"partitions{m}" for m in range(8)] + ["w0", "w1", "w2", "w3", "uber", "passes", "channels4", "indices4", "channels5", "variations", "perceptual", "search", "only6",
           "tries13", "tries0", "tries2"] + [f"opaque{m}" for m in range(7)] + ["tries7", "f0", "f1", "f2", "f3"] + [f"alpha{m}" for m in range(4, 8)] + ["colours4", "colours5"])


class Reference:
    def __init__(self, path):
        self.dll = ctypes.CDLL(path)
        self.dll.bc_init(0)
        self.dll.bc7e_blocks.restype = None

    def preset(self, k, perceptual):
        v = np.zeros(42, np.int32)
        self.dll.bc7e_preset(k, perceptual, ctypes.c_void_p(v.ctypes.data))
        return dict(zip(COLUMNS, v.tolist()))

    def encode(self, p, settings):
        b, ints = levels.blocks_of(p), np.array([settings[c] for c in COLUMNS], np.int32)
        out = np.zeros((len(b), 16), np.uint8)
        self.dll.bc7e_blocks(*(ctypes.c_void_p(a.ctypes.data) for a in (ints, b, out)), len(b))
        return out


def only(opaque=None, alpha=None):
    s = {}
    if opaque is not None:
        s |= {f"opaque{m}": int(m in opaque) for m in range(7)}
    if alpha is not None:
        s |= {f"alpha{m}": int(m in alpha) for m in range(4, 8)}
    return s


def cases(ref):
    """(width, height, alphas, preset or '-', settings)"""
    whole, part, tiny = (levels.SIDE, levels.SIDE), (126, 127), (30, 18)
    for k in range(7):
        for perceptual in (1, 0):
            for kind in ("opaque", "alpha"):
                yield (*(whole if k < 4 else part), kind, k, ref.preset(k, perceptual))
    linear, seen = ref.preset(4, 0), ref.preset(4, 1)
    # each mode alone, then each setting alone
    one = [only(opaque=(m,)) for m in range(7)] + [only(alpha=(m,)) for m in range(4, 8)]
    one += [only(opaque=(4,), alpha=(4,)) | dict(channels4=1 << c, indices4=i) for c in range(4) for i in (1, 2)]
    one += [only(opaque=(5,), alpha=(5,)) | dict(channels5=1 << c) for c in range(4)]
    one += [only(alpha=(4, 5)) | dict(colours4=0, colours5=0), dict(passes=0), dict(passes=3), dict(uber=3), dict(uber=1, variations=1), dict(uber=1, variations=2), dict(uber=2, variations=4),
            dict(search=0, uber=1), dict(f0=3, f1=0, f2=2, f3=5), dict(w0=1024, w1=1024, w2=1024, w3=1024), dict(w0=0, w1=0, w2=0, w3=4096), dict(w0=2900, w1=5, w2=0, w3=1191)]
    one += [only(opaque=(1, 3), alpha=(7,)) | dict(tries13=n, tries7=n) for n in (1, 2, 3, 5, 63, 64)]
    one += [only(opaque=(1, 3), alpha=(7,)) | dict(partitions1=n, partitions7=n, tries13=t, tries7=t) for n, t in ((1, 1), (2, 1), (34, 1), (35, 1), (36, 1), (40, 4))]
    one += [only(opaque=(0, 2)) | dict(partitions0=a, partitions2=b, tries0=t, tries2=t) for a, b, t in ((16, 64, 3), (16, 64, 16), (1, 1, 1), (3, 20, 4))]
    for s in one:
        yield (*part, "mixed", "-", linear | s)
        if any((seen | s)[f"opaque{m}"] for m in (0, 1, 2, 3, 6)) and any((seen | s)[f"alpha{m}"] for m in range(4, 8)) and (s.get("channels4", 1) & s.get("channels5", 1) & 1):
            yield (*part, "mixed", "-", seen | s)
    rng = np.random.default_rng(0xBC7E)
    for k in range(48):
        s = dict(ref.preset(int(rng.integers(0, 7)), k % 2))
        t = lambda: int(rng.choice([1, 1, 2, 3, 4, 7]))
        s |= dict(uber=int(rng.integers(0, 5)), passes=int(rng.integers(0, 3)), variations=int(rng.integers(0, 8)), search=int(rng.random() < .4), tries13=t(), tries0=t(), tries2=t(), tries7=t(),
                  channels4=int(rng.integers(0, 8)) * 2 + 1, channels5=int(rng.integers(0, 8)) * 2 + 1, indices4=int(rng.integers(1, 4)), colours4=int(rng.random() < .6), colours5=int(rng.random() < .6))
        s |= {f"opaque{m}": int(rng.random() < .6) for m in range(7)} | {f"alpha{m}": int(rng.random() < .6) for m in range(4, 8)}
        s |= {f"partitions{m}": int(rng.choice([16, 9] if m == 0 else [64, 64, 48, 35, 12])) for m in (0, 1, 2, 7)}
        s |= dict(only6=0, opaque6=1 if k % 3 else s["opaque6"])
        if not any(s[f"opaque{m}"] for m in (0, 1, 2, 3, 6)):
            s["opaque3"] = 1
        if not any(s[f"alpha{m}"] for m in range(4, 8)):
            s["alpha5"] = 1
        if k % 4 == 1:
            s |= dict(w0=int(rng.integers(0, 900)), w1=int(rng.integers(0, 900)), w2=int(rng.integers(0, 900)), w3=int(rng.integers(0, 900)))
        yield (*(part if k % 4 else tiny), ("mixed", "opaque", "alpha")[k % 3], "-", s)


def rows(ref):
    picture = levels.picture()
    for w, h, kind, preset, s in cases(ref):
        s = s | dict(partitions3=s["partitions1"])
        yield [str(w), str(h), kind, str(preset)] + [str(s[c]) for c in COLUMNS], bc7enc.piece(picture, w, h, kind), s


def main():
    checking = len(sys.argv) > 2 and sys.argv[1] == "check"
    dll = sys.argv[3 if checking else 1:]
    ref = Reference(dll[0] if dll else "D:/users/tj/Projects/_refs/bcref/bcref.dll")
    lines, seen, bad, modes = [], 0, 0, np.zeros(8, int)
    for k, (row, p, s) in enumerate(rows(ref)):
        blocks = ref.encode(p, s)
        lines.append("\t".join(row + [hashlib.sha256(blocks.tobytes()).hexdigest()[:32]]))
        modes += np.bincount([(int(x) & -int(x)).bit_length() - 1 for x in blocks[:, 0]], minlength=8)
        path = os.path.join(sys.argv[2], f"bc7e_{k}.bin") if checking else None
        if path and os.path.exists(path):
            seen += 1
            ours = np.fromfile(path, np.uint8).reshape(-1, 16)
            wrong = np.nonzero((ours != blocks).any(1))[0]
            if len(wrong):
                bad += 1
                j = wrong[0]
                print(f"bc7e_{k} {' '.join(row)}: {len(wrong)} of {len(ours)} blocks, first {j}: {ours[j].tobytes().hex()}, bc7e {blocks[j].tobytes().hex()}, "
                      f"pixels {levels.blocks_of(p)[j].tolist()}")
    if checking:
        print(f"{seen} cases, {bad} wrong")
        sys.exit(1 if bad or not seen else 0)
    with open(os.path.join(levels.DATA, "BcnEnc", "bc7e.tsv"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines), "cases, blocks of each mode", modes.tolist())


if __name__ == "__main__":
    main()

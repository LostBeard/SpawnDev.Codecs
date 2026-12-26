"""Fixtures for BcnRateDistortionGpu: what the rate-distortion pass of bc7enc_rdo (MIT or public domain) makes of blocks, for our pass to match bit for bit.

Usage: py -3.13 -P make_rdo_fixtures.py [bcref.dll]                    (bcref/build.bat builds it)
       py -3.13 -P make_rdo_fixtures.py check <folder> [bcref.dll]     compares the blocks that the tests wrote (CODECS_DUMP_DIR, its folder bcn); exit 0 = all right

Writes TestData/BcnEnc/rdo.tsv, a line a case: the picture (width, height, kind: see picture_of), the format, the settings in the order of COLUMNS, and the SHA-256 (the first 16 bytes) of
the blocks before (rgbcx's or bc7enc's) and after. Cases with weights, a greatest growth of the error or exact blocks that stay go to the pass itself (ert::reduce_entropy); the others to
bc7enc_rdo's rdo_bc_encoder, which chooses its parameters.
"""
import ctypes
import gzip
import hashlib
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_bc7_fixtures as bc7enc  # noqa: E402
import make_rgbcx_fixtures as levels  # noqa: E402

# level: of BC1's and BC3's colours, or BC7's uber level; part: blocks of a part (0: all); scale below 0: chosen from lambda
DEFAULTS = dict(level=10, three=1, black=0, interpolation=0, look=128, two=1, moved=0, flat=1, keep=0, part=0, w0=1, w1=1, w2=1, w3=1, lamb=1.0, scale=-1.0, deviation=18.0, growth=10.0)
COLUMNS = list(DEFAULTS)
INTS = COLUMNS.index("lamb")


def picture_of(w, h, kind):
    if kind == "film":      # the film frame of the encoder's fixtures, 320x180, over and over
        with gzip.open(os.path.join(levels.DATA, "BcnEnc", "bbb.rgba.gz")) as f:
            frame = np.frombuffer(f.read(), np.uint8).reshape(180, 320, 4)
        return np.ascontiguousarray(frame[np.arange(h) % 180][:, :w])
    if kind == "flat":      # flat areas of all sizes between blocks of noise, some with a little noise of their own
        y, x = (a.astype(np.uint32) for a in np.mgrid[:h, :w])
        bx, by = x >> 2, y >> 2
        with np.errstate(over="ignore"):
            def noise(a, b, c):
                n = a * np.uint32(374761393) + b * np.uint32(668265263) + np.uint32(c * 69069)
                n = (n ^ (n >> np.uint32(13))) * np.uint32(1274126177)
                return (n >> np.uint32(16)) & np.uint32(255)
            busy = ((bx % 13 == 0) & (by % 7 != 3)) | (by % 17 == 0) | (noise(bx, by, 9) < 3)
            some = noise(bx, by, 10) < 60
            out = np.zeros((h, w, 4), np.uint8)
            for c in range(4):
                base = 40 + 50 * c + 9 * (bx // 26)
                out[..., c] = np.where(busy, noise(x, y, c), base + np.where(some, noise(x, y, c + 4) % 7, 0))
        out[..., 3] = 255
        return out
    return bc7enc.piece(levels.picture(), w, h, kind)


def pointer(a):
    return ctypes.c_void_p(a.ctypes.data)


class Reference:
    def __init__(self, path):
        self.levels, self.bc7 = levels.Reference(path), bc7enc.Reference(path)
        self.dll = ctypes.CDLL(path)

    def before(self, p, form, s):
        if form == "bc7":
            return self.bc7.encode(p, bc7enc.DEFAULTS | bc7enc.LINEAR | dict(uber=s["level"]))
        size = 8 if form in ("bc1", "bc4") else 16
        return np.frombuffer(self.levels.encode(p, form, s["level"], s["three"], s["black"], s["interpolation"], 3, 3), np.uint8).reshape(-1, size)

    def after(self, p, form, s, blocks):
        out, number = blocks.copy(), int(form[2:])
        if s["keep"] or s["growth"] != 10 or (s["w0"], s["w1"], s["w2"], s["w3"]) != (1, 1, 1, 1):
            assert not s["flat"] and not s["part"] and s["scale"] >= 0 and number in (1, 4, 7) and not s["interpolation"] and s["three"] and s["black"]
            w = [s["w0"], s["w1"], s["w2"], s["w3"]]
            w = w if number == 7 else (w[:3] + [0] if number == 1 else [1, 0, 0, 0])
            ints = np.array([s["look"], s["two"], s["moved"], s["keep"]] + w, np.int32)
            floats = np.array([s["lamb"], s["scale"], s["deviation"], s["growth"]], np.float32)
            assert self.dll.ert_blocks(number, pointer(ints), pointer(floats), pointer(levels.blocks_of(p)), pointer(out), len(out))
            return out
        parts = len(out) // s["part"] if s["part"] else 1
        assert parts == 1 or (len(out) >= 4096 and parts * s["part"] == len(out))
        ints = np.array([s["look"], s["two"], s["moved"], s["flat"], parts, s["three"], s["black"], s["interpolation"]], np.int32)
        floats = np.array([s["lamb"], s["scale"], s["deviation"]], np.float32)
        p = np.ascontiguousarray(p)
        assert self.dll.rdo_blocks(number, pointer(ints), pointer(floats), pointer(p), p.shape[1], p.shape[0], pointer(out))
        return out


def cases():
    whole, part, tiny = (256, 256), (126, 127), (62, 66)
    forms = ("bc1", "bc3", "bc4", "bc5", "bc7")
    for form in forms:
        for k, lamb in enumerate((.25, 1.0, 5.0)):
            for kind in ("film", "flat"):
                yield (*whole, kind, form, dict(part=128 >> k, lamb=lamb, level=0 if form == "bc7" else 10))
        yield (*part, "film", form, dict(lamb=2.0, level=1 if form == "bc7" else 10))
        yield (*tiny, "mixed", form, dict(lamb=.5, level=5 if form != "bc7" else 1))
    one = [dict(two=0), dict(moved=1), dict(flat=0), dict(look=1), dict(look=40), dict(look=1024), dict(look=4096, two=0), dict(scale=0.0), dict(scale=70.0), dict(deviation=4.0),
           dict(deviation=90.0), dict(lamb=.001), dict(lamb=1000.0)]
    for form in ("bc1", "bc7", "bc3"):
        for s in one:
            yield (*(tiny if form == "bc3" or "moved" in s else (160, 92)), "film", form, dict(s, level=s.get("level", 0 if form == "bc7" else 10)))
    for s in (dict(three=0), dict(black=1), dict(interpolation=1), dict(interpolation=2, black=1), dict(interpolation=3), dict(level=0), dict(level=18, black=1)):
        yield (*part, "film", "bc1", s)
        yield (*tiny, "mixed", "bc1", dict(s, lamb=3.0))
    yield (*part, "mixed", "bc3", dict(interpolation=2, lamb=3.0))
    alone = dict(flat=0, scale=20.0)
    for form in ("bc1", "bc4", "bc7"):
        extra = dict(alone, black=1, level=0 if form == "bc7" else 10)
        for s in (dict(keep=1), dict(growth=1.0), dict(growth=1.05, lamb=5.0), dict(w0=3, w1=7, w2=1, w3=5), dict(w0=1000, w1=2000, w2=90, w3=1006), dict(w0=0, w1=1, w2=0, w3=0, keep=1, moved=1)):
            if form != "bc4" or "w0" not in s:
                yield (*tiny, "film" if "growth" in s else "flat", form, dict(extra) | s)
    rng = np.random.default_rng(0x2D0)
    for k in range(40):
        form = forms[k % 5]
        s = dict(level=int(rng.integers(0, 3)) if form == "bc7" else int(rng.integers(0, 13)), look=int(rng.choice([8, 16, 64, 128, 200, 256, 512])), two=int(rng.random() < .7), moved=int(rng.random() < .15),
                 flat=int(rng.random() < .7), lamb=float(rng.choice([.05, .4, 1.5, 3, 10])), scale=float(rng.choice([-1, -1, 2, 30])), deviation=float(rng.choice([18, 18, 7])))
        if form == "bc1":
            s |= dict(three=int(rng.random() < .7), interpolation=int(rng.integers(0, 4)))
            s |= dict(black=int(s["three"] and rng.random() < .5))
        if k % 4 == 0 and not s["moved"]:
            yield (*whole, ("film", "flat", "mixed")[k % 3], form, dict(s, part=int(rng.choice([32, 64, 128]))))
        else:
            yield (int(rng.integers(5, 90)), int(rng.integers(5, 90)), ("film", "flat", "mixed", "opaque")[k % 4], form, s)


def rows(ref):
    for w, h, kind, form, settings in cases():
        s = DEFAULTS | settings
        p = picture_of(w, h, kind)
        before = ref.before(p, form, s)
        yield [str(w), str(h), kind, form] + [str(s[c]) if i < INTS else str(np.float32(s[c])) for i, c in enumerate(COLUMNS)], before, ref.after(p, form, s, before)


def main():
    checking = len(sys.argv) > 2 and sys.argv[1] == "check"
    dll = sys.argv[3 if checking else 1:]
    ref = Reference(dll[0] if dll else "D:/users/tj/Projects/_refs/bcref/bcref.dll")
    lines, seen, bad, changed, total = [], 0, 0, 0, 0
    for k, (row, before, after) in enumerate(rows(ref)):
        lines.append("\t".join(row + [hashlib.sha256(b.tobytes()).hexdigest()[:32] for b in (before, after)]))
        changed, total = changed + int((before != after).any(1).sum()), total + len(after)
        path = os.path.join(sys.argv[2], f"rdo_{k}.bin") if checking else None
        if path and os.path.exists(path):
            seen += 1
            ours = np.fromfile(path, np.uint8).reshape(after.shape)
            wrong = np.nonzero((ours != after).any(1))[0]
            if len(wrong):
                bad += 1
                j = wrong[0]
                print(f"rdo_{k} {' '.join(row)}: {len(wrong)} of {len(ours)} blocks, first {j}: {ours[j].tobytes().hex()}, bc7enc_rdo {after[j].tobytes().hex()}, before {before[j].tobytes().hex()}")
    if checking:
        print(f"{seen} cases, {bad} wrong")
        sys.exit(1 if bad or not seen else 0)
    with open(os.path.join(levels.DATA, "BcnEnc", "rdo.tsv"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(len(lines), "cases,", changed, "of", total, "blocks changed")


if __name__ == "__main__":
    main()

"""Compares the blocks that BcnEncoderGpu's level tests wrote (CODECS_DUMP_DIR, its folder bcn) with rgbcx's and names the first wrong block of each case.

Usage: py -3.13 -P check_rgbcx_blocks.py <folder> [bcref.dll]          exit 0 = all right
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_rgbcx_fixtures as fixtures  # noqa: E402

ref = fixtures.Reference(sys.argv[2] if len(sys.argv) > 2 else "D:/users/tj/Projects/_refs/bcref/bcref.dll")
picture, seen, bad = fixtures.picture(), 0, 0
for form, w, h, *settings in fixtures.cases():
    path = os.path.join(sys.argv[1], "_".join(map(str, (form, w, h, *settings))) + ".bin")
    if not os.path.exists(path):
        continue
    seen += 1
    size = 8 if form in ("bc1", "bc4") else 16
    ours = np.fromfile(path, np.uint8).reshape(-1, size)
    theirs = np.frombuffer(ref.encode(picture[:h, :w], form, *settings), np.uint8).reshape(-1, size)
    wrong = np.nonzero((ours != theirs).any(1))[0]
    if len(wrong):
        bad += 1
        k = wrong[0]
        print(f"{os.path.basename(path)}: {len(wrong)} of {len(ours)} blocks, first {k} (kinds {np.bincount(wrong % 17, minlength=17).tolist()}): "
              f"{ours[k].tobytes().hex()}, rgbcx {theirs[k].tobytes().hex()}, pixels {fixtures.blocks_of(picture[:h, :w])[k].tolist()}")
print(f"{seen} cases, {bad} wrong")
sys.exit(1 if bad or not seen else 0)

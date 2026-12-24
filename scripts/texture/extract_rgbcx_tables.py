"""The tables of rgbcx (bc7enc_rdo, Richard Geldreich, Jr., MIT or public domain) that BcnEncoderGpu's levels need.

Reads rgbcx.cpp and rgbcx_table4.h of https://github.com/richgel999/bc7enc_rdo and writes SpawnDev.Codecs/Images/Texture/RgbcxTables.bin, 32-bit words, little endian
(RgbcxKernels names the places):
  969    the ways to spread 16 pixels over four colours, in order along the line: where the second, third and fourth colour begin (5 bits each)
  38760  for each of them the 128 ways that were best most often where it was the first guess, best first: numbers of 10 bits, packed
  153    the ways to spread them over three colours: where the middle and the last one begin
  1224   for each of them its 32 best ones, a byte each
  96     the values between two neighbours of 5 (32) and of 6 bits (64) at which rounding goes up, as binary32
  16     the steps of the search for better ends: red, green and blue plus 1, 2 bits each, and the number of the step back

Usage: py -3.13 -P extract_rgbcx_tables.py <folder with rgbcx.cpp>
"""
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "..", "SpawnDev.Codecs", "Images", "Texture", "RgbcxTables.bin")
folder = sys.argv[1]
source = open(os.path.join(folder, "rgbcx.cpp"), encoding="utf-8").read()


def body(name):
    text = source[source.index(name):]
    text = text[text.index("{"):]
    return re.sub(r"//.*", "", text[:text.index("};")])


def ints(text):
    return np.array([int(x) for x in re.findall(r"-?\d+", text)], np.int64)


def floats(name):
    return np.array([float(x) for x in re.findall(r"[\d.]+(?:e\+?\d+)?(?=f)", body(name))], np.float32)


orders4 = ints(body("g_unique_total_orders4[NUM")).reshape(-1, 4)
orders3 = ints(body("g_unique_total_orders3[NUM")).reshape(-1, 3)
best4 = ints(re.sub(r"//.*", "", open(os.path.join(folder, "rgbcx_table4.h")).read())).reshape(969, 128)
best3 = ints(body("g_best_total_orderings3[NUM")).reshape(153, 32)
midpoints = np.concatenate([floats("g_midpoint5[32]"), floats("g_midpoint6[64]")])
steps = ints(body("s_adjacent_voxels[16][4]")).reshape(16, 4)
assert len(orders4) == 969 and len(orders3) == 153 and len(midpoints) == 96
assert (orders4.sum(1) == 16).all() and (orders3.sum(1) == 16).all() and best4.max() < 969 and best3.max() < 153

starts4 = orders4.cumsum(1)
# three colours lie in the order 0, 2, 1 along the line
starts3 = np.stack([orders3[:, 0], orders3[:, 0] + orders3[:, 2]], 1)
bits = ((best4.reshape(-1, 1) >> np.arange(10)) & 1).astype(np.uint8)
words = np.concatenate([
    (starts4[:, 0] | starts4[:, 1] << 5 | starts4[:, 2] << 10).astype("<u4"),
    np.packbits(bits.reshape(-1), bitorder="little").view("<u4"),
    (starts3[:, 0] | starts3[:, 1] << 5).astype("<u4"),
    best3.astype(np.uint8).reshape(-1).view("<u4"),
    midpoints.view("<u4"),
    (steps[:, 0] + 1 | (steps[:, 1] + 1) << 2 | (steps[:, 2] + 1) << 4 | steps[:, 3] << 6).astype("<u4"),
])
assert len(words) == 969 + 38760 + 153 + 1224 + 96 + 16
open(OUT, "wb").write(words.astype("<u4").tobytes())
print(len(words), "words")

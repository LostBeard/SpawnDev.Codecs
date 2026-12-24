#!/usr/bin/env python3
"""
Generates SpawnDev.Codecs.Demo.Shared/TestData/AvifGainMap/cases.tsv and cases.gz: gain maps applied in double precision (ISO 21496-1, H.273's curves, SDR white = 203 nits), each value
rounded to the nearest. libavif 1.4.2 (avifRGBImageApplyGainMap, float arithmetic) applies the same ones, and has to agree: within 2 steps of 65535, but for colours whose light is
small beside another one's in the same pixel, where its floats lose digits (in one place 45 steps).

cases.gz holds 16-bit little-endian samples: the base picture (WIDTH x HEIGHT, RGBA), the gain map (the same size, RGBA), then for each line of cases.tsv the result (RGB). The map has the
picture's size, so that libavif's scaler, which places samples otherwise than we do, has no part in it.

cases.tsv: base primaries, base transfer, alternate primaries, 1 = the gain counts in the base's primaries, the display's headroom, output primaries, output transfer, base headroom,
alternate headroom, then minimum, maximum, gamma, base offset, alternate offset, each for red, green and blue. Fractions are written n/d.

Run:   python -I scripts/images/make_avif_gainmap_fixtures.py <avif_gainmap_ref.dll>        (the DLL: see avif_gainmap_ref.c; nothing but Python's own modules is needed)
"""
import array
import ctypes
import gzip
import math
import os
import random
import sys

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "AvifGainMap")
WIDTH, HEIGHT = 32, 16

# minimum, maximum, gamma, base offset, alternate offset
PHOTO = [["-256907/1000000", "-52273/200000", "-70071/250000"], ["1277177/1000000", "1277203/1000000", "1277969/1000000"], ["119223/125000", "188219/200000", "459711/500000"], ["1/64"] * 3, ["1/64"] * 3]
WIDE = [["-1/1", "-1/2", "-1/3"], ["11/1", "12/2", "13/3"], ["1/1", "1/2", "1/3"], ["0/1000", "10/1000", "20/1000"], ["0/1000", "20/1000", "40/1000"]]
ONE = [["0/1"] * 3, ["3/1"] * 3, ["22/10"] * 3, ["-1/100"] * 3, ["1/50"] * 3]
FLAT = [["1/2"] * 3, ["1/2"] * 3, ["1/1"] * 3, ["0/1"] * 3, ["0/1"] * 3]

# base primaries and transfer, alternate primaries, in the base's primaries, headrooms of base and alternate, the display's, output primaries and transfer, numbers
CASES = [
    (1, 13, 9, 1, "0/1", "13/10", 1.3, 9, 16, PHOTO), (1, 13, 9, 1, "0/1", "13/10", 0.65, 1, 13, PHOTO), (1, 13, 9, 0, "0/1", "13/10", 1.3, 9, 18, PHOTO), (1, 13, 9, 0, "0/1", "13/10", 0.4, 12, 16, PHOTO),
    (9, 16, 1, 1, "13/10", "0/1", 0.0, 1, 13, PHOTO), (9, 16, 1, 0, "13/10", "0/1", 0.0, 1, 13, PHOTO), (9, 16, 1, 0, "13/10", "0/1", 0.9, 9, 16, PHOTO), (9, 18, 12, 0, "13/10", "0/1", 0.0, 12, 13, PHOTO),
    (1, 16, 1, 1, "6/2", "0/1", 0.0, 1, 13, WIDE), (1, 16, 1, 1, "6/2", "0/1", 2.5, 1, 16, WIDE), (12, 13, 12, 1, "0/1", "3/1", 3.0, 12, 16, WIDE), (12, 13, 9, 0, "0/1", "3/1", 1.0, 9, 18, WIDE),
    (1, 13, 1, 1, "0/1", "2/1", 2.0, 1, 16, ONE), (1, 13, 1, 1, "0/1", "2/1", 5.0, 9, 8, ONE), (9, 1, 9, 1, "0/1", "2/1", 1.0, 9, 1, ONE), (9, 14, 9, 1, "0/1", "2/1", 0.5, 1, 13, ONE),
    (4, 4, 4, 1, "0/1", "2/1", 1.0, 4, 4, FLAT), (5, 5, 5, 1, "0/1", "2/1", 1.0, 5, 5, FLAT), (7, 7, 7, 1, "0/1", "2/1", 1.0, 7, 7, FLAT), (8, 8, 9, 0, "0/1", "2/1", 1.0, 9, 8, FLAT),
    (1, 9, 1, 1, "0/1", "2/1", 1.0, 1, 13, FLAT), (1, 10, 1, 1, "0/1", "2/1", 1.0, 1, 13, FLAT), (1, 13, 1, 1, "0/1", "2/1", 0.25, 1, 9, FLAT), (1, 13, 1, 1, "0/1", "2/1", 0.25, 1, 10, FLAT),
    (11, 17, 11, 1, "0/1", "2/1", 0.5, 11, 17, FLAT), (22, 6, 1, 0, "0/1", "2/1", 1.0, 12, 13, FLAT), (10, 8, 1, 0, "0/1", "2/1", 1.0, 10, 8, FLAT), (1, 13, 1, 1, "0/1", "0/1", 2.0, 9, 16, PHOTO),
]


def pictures():
    """Greys from black to white, the corners of the colour cube, and random colours; random gains with both ends."""
    r = random.Random(20261224)
    base, gains = array.array("H"), array.array("H")
    for i in range(WIDTH * HEIGHT):
        if i < 128:
            v = i * 65535 // 127 if i >= 8 else i * i
            rgb = [v, v, v]
        elif i < 136:
            rgb = [65535 * (i >> k & 1) for k in range(3)]
        else:
            rgb = [min(65535, int(65536 * r.random() ** 1.5)) for _ in range(3)]
        base.extend(rgb + [r.randrange(65536)])
        gains.extend([[0] * 3, [65535] * 3, [1] * 3, [r.randrange(65536) for _ in range(3)]][min(i % 16, 3)] + [65535])
    return base, gains


# ------------------------------------------------------------------------------------------------------------------------------------------
# The same in double precision
# ------------------------------------------------------------------------------------------------------------------------------------------

CHROMATICITIES = {1: ((.64, .33), (.30, .60), (.15, .06), (.3127, .3290)), 4: ((.67, .33), (.21, .71), (.14, .08), (.310, .316)), 5: ((.64, .33), (.29, .60), (.15, .06), (.3127, .3290)),
                  7: ((.630, .340), (.310, .595), (.155, .070), (.3127, .3290)), 8: ((.681, .319), (.243, .692), (.145, .049), (.310, .316)),
                  9: ((.708, .292), (.170, .797), (.131, .046), (.3127, .3290)), 10: ((1, 0), (0, 1), (0, 0), (1 / 3, 1 / 3)), 11: ((.680, .320), (.265, .690), (.150, .060), (.314, .351)),
                  12: ((.68, .32), (.265, .69), (.15, .06), (.3127, .3290)), 22: ((.630, .340), (.295, .605), (.155, .077), (.3127, .3290))}
BRADFORD = [[.8951, .2664, -.1614], [-.7502, 1.7135, .0367], [.0389, -.0685, 1.0296]]


def broken(v, a, b, slope, power):
    return v / slope if v < slope * b else ((v + a) / (1 + a)) ** power


def light(transfer, v):
    """The light of a stored value from 0 to 1."""
    if transfer in (1, 6, 14, 15):
        return broken(v, 0.09929682680944, 0.018053968510807, 4.5, 1 / .45)
    if transfer == 7:
        return broken(v, 0.111572195921731, 0.022821585529445, 4, 1 / .45)
    if transfer == 13:
        return broken(v, 0.0550107189475866, 0.0030412825601275209, 12.92, 2.4)
    if transfer in (4, 5, 8):
        return v ** {4: 2.2, 5: 2.8, 8: 1}[transfer]
    if transfer in (9, 10):
        return 10 ** ((transfer / 2 - 2.5) * (v - 1)) if v > 0 else {9: .01, 10: .00316227766}[transfer] / 2
    if transfer == 16:
        p = v ** (32 / 2523)
        return (max(p - 107 / 128, 0) / (2413 / 128 - 2392 / 128 * p)) ** (8192 / 1305) * 10000 / 203
    if transfer == 17:
        return v ** 2.6 * 52.37 / 48
    if transfer == 18:
        return ((4 * v * v if v <= .5 else math.exp((v - 0.55991073) / 0.17883277) + 0.28466892) / 12) ** 1.2 * 1000 / 203
    raise ValueError(transfer)


def stored(transfer, wanted):
    """The other way, by halving."""
    if wanted <= light(transfer, 0):
        return 0.0
    if wanted >= light(transfer, 1):
        return 1.0
    low, high = 0.0, 1.0
    for _ in range(50):
        middle = (low + high) / 2
        if light(transfer, middle) <= wanted:
            low = middle
        else:
            high = middle
    return low


def product(a, b):
    return [[sum(a[i][k] * b[k][j] for k in range(3)) for j in range(len(b[0]))] for i in range(3)]


def apply(m, v):
    return [sum(a * b for a, b in zip(row, v)) for row in m]


def inverse(m):
    d = sum(m[0][i] * (m[1][(i + 1) % 3] * m[2][(i + 2) % 3] - m[1][(i + 2) % 3] * m[2][(i + 1) % 3]) for i in range(3))
    return [[(m[(j + 1) % 3][(i + 1) % 3] * m[(j + 2) % 3][(i + 2) % 3] - m[(j + 1) % 3][(i + 2) % 3] * m[(j + 2) % 3][(i + 1) % 3]) / d for j in range(3)] for i in range(3)]


def to_xyz(primaries):
    """RGB to XYZ, with the white adapted to D50 (Bradford)."""
    c = CHROMATICITIES[primaries]
    m = [[c[i][0] for i in range(3)], [c[i][1] for i in range(3)], [1 - sum(c[i]) for i in range(3)]]
    white = [c[3][0] / c[3][1], 1, (1 - sum(c[3])) / c[3][1]]
    amounts = apply(inverse(m), white)
    m = [[m[i][j] * amounts[j] for j in range(3)] for i in range(3)]
    seen, wanted = apply(BRADFORD, white), apply(BRADFORD, [.9642, 1, .8249])
    return product(product(inverse(BRADFORD), [[BRADFORD[i][j] * wanted[i] / seen[i] for j in range(3)] for i in range(3)]), m)


def between(a, b):
    return [[1, 0, 0], [0, 1, 0], [0, 0, 1]] if a == b else product(inverse(to_xyz(b)), to_xyz(a))


def exact(base, gains, case):
    """For each colour the value from 0 to 65535 before rounding, and its light and the brightest of its pixel."""
    bp, bt, ap, in_base, hb, ha, display, op, ot, numbers = case
    fraction = lambda t: int(t.split("/")[0]) / int(t.split("/")[1])
    hb, ha, (low, high, gamma, add, take) = fraction(hb), fraction(ha), [[fraction(x) for x in row] for row in numbers]
    weight = 0 if hb == ha else min(max((display - hb) / (ha - hb), 0), 1) * (-1 if ha < hb else 1)
    counts = bp if in_base or weight == 0 else ap
    first, last, result = between(bp, counts), between(counts, op), []
    for i in range(0, 4 * WIDTH * HEIGHT, 4):
        v = apply(first, [light(bt, base[i + c] / 65535) for c in range(3)])
        if weight:
            v = [(v[c] + add[c]) * 2 ** (weight * (low[c] + (high[c] - low[c]) * (gains[i + c] / 65535) ** (1 / gamma[c]))) - take[c] for c in range(3)]
        top = max(abs(x) for x in v)
        result.extend((stored(ot, x) * 65535, x, top) for x in apply(last, v))
    return result


def main():
    ref = ctypes.CDLL(os.path.abspath(sys.argv[1]))
    base, gains = pictures()
    count = WIDTH * HEIGHT * 4
    a, b, out = (ctypes.c_uint16 * count)(*base), (ctypes.c_uint16 * count)(*gains), (ctypes.c_uint16 * count)()
    data, lines, why = base.tobytes() + gains.tobytes(), [], ctypes.create_string_buffer(300)
    differ = furthest = 0
    for case in CASES:
        bp, bt, ap, in_base, hb, ha, display, op, ot, numbers = case
        n = [int(x.split("/")[0]) for row in numbers for x in row]
        d = [int(x.split("/")[1]) for row in numbers for x in row]
        heads = [int(x) for h in (hb, ha) for x in h.split("/")]
        e = ref.ref_apply(a, WIDTH, HEIGHT, bp, bt, b, WIDTH, HEIGHT, (ctypes.c_int32 * 15)(*n), (ctypes.c_uint32 * 15)(*d), (ctypes.c_uint32 * 4)(*heads), in_base, ap, ctypes.c_float(display),
                          op, ot, out, why, 300)
        if e != 0:
            sys.exit(f"libavif refuses case {len(lines)}: {why.value.decode()}")
        assert all(out[i] == base[i] for i in range(3, count, 4)), "alpha is not the base's"
        truth = exact(base, gains, case)
        for (value, mine, top), theirs in zip(truth, [out[i] for i in range(count) if i % 4 != 3]):
            off = abs(value - theirs)
            differ += off > .51
            furthest = max(furthest, off)
            # What an error in the pixel's brightest light may do to this one. PQ's curve in floats knows bright light to 7e-5 only: p = v^(1/78.8) is right to 6e-8, near 1 the
            # denominator 18.85 - 18.69 p is 0.16, and the quotient goes in with the power 6.3.
            error = (7e-5 if bt == 16 else 2e-6) * top
            slack = 65535 * (stored(ot, mine + error) - stored(ot, mine - error))
            assert off <= 2 + slack, f"case {len(lines)}: libavif has {theirs}, exact is {value}, light {mine} beside {top}"
        data += array.array("H", [round(v[0]) for v in truth]).tobytes()
        lines.append("\t".join([str(v) for v in (bp, bt, ap, in_base, display, op, ot, hb, ha)] + [x for row in numbers for x in row]))
    with open(os.path.join(OUT, "cases.gz"), "wb") as f:
        f.write(gzip.compress(data, 9, mtime=0))
    with open(os.path.join(OUT, "cases.tsv"), "w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} cases, {len(data)} bytes; libavif is more than half a step off at {differ} of {len(lines) * WIDTH * HEIGHT * 3} values, by {furthest:.2f} at most")


main()

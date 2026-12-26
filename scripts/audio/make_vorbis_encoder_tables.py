"""The setup tables of libvorbis's encoder, taken from its C headers: SpawnDev.Codecs/Audio/Vorbis/Encoder/VorbisEncoderTables.bin.gz.

libvorbis (BSD-3-Clause, see NOTICE.md) has 17 setup templates (sample rates by coupling), 812 static codebooks and the tables of its psychoacoustic model as C initializers. This script reads
them with a small parser and writes them as one tree of values, which VorbisEncoderTables.cs reads:

value    = b"N" (a null pointer) | b"I" int32 | b"D" float64 | b"L" count (int32) values | b"A" count (int32) int32 values | b"R" count (int32) float64 values
         | b"B" count (int32) bytes (code lengths) | b"F" count (int32) float32 values
the file = L [ books: L of L [dim, lengths, maptype, q_min, q_delta, q_quant, q_sequencep, quantlist or null],
               templates: L of ve_setup_data_template (its fields in order; a pointer to a codebook is the index of the book, an array of structs a list of lists),
               _psy_info_template, ATH, tonemasks (17 x 6 x 56),
               windows: A of pairs: the place in the eight window tables one after another, and how many floats lie between its value and the formula's ]

The window tables are what the formula of the specification gives, but for the last digits of some values; the file has those.

Usage: python -I make_vorbis_encoder_tables.py <folder of libvorbis-1.3.7>
"""
import gzip
import math
import os
import re
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs", "Audio", "Vorbis", "Encoder", "VorbisEncoderTables.bin.gz"))
SETUPS = ["ve_setup_44_stereo", "ve_setup_44_51", "ve_setup_44_uncoupled", "ve_setup_32_stereo", "ve_setup_32_uncoupled", "ve_setup_22_stereo", "ve_setup_22_uncoupled",
          "ve_setup_16_stereo", "ve_setup_16_uncoupled", "ve_setup_11_stereo", "ve_setup_11_uncoupled", "ve_setup_8_stereo", "ve_setup_8_uncoupled", "ve_setup_X_stereo",
          "ve_setup_X_uncoupled", "ve_setup_XX_stereo", "ve_setup_XX_uncoupled"]
TOKEN = re.compile(r"\s*(?:([A-Za-z_]\w*)|([+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?)[fFlL]?|(.))", re.S)
# a definition: static const <type> <name>[..]... = <initializer>;
DEFINITION = re.compile(r"static\s+(?:const\s+)?([A-Za-z_]\w*)[\s*]*(?:const[\s*]*)*([A-Za-z_]\w*)\s*((?:\[[^\]]*\])*)\s*=\s*", re.S)


class Name(str):
    """A reference to another definition."""


def initializer(text, at):
    """The value that starts at text[at]: a number, a Name, or a list."""
    m = TOKEN.match(text, at)
    name, number, other = m.groups()
    at = m.end()
    if name is not None:
        if name == "NULL":
            return None, at
        return Name(name), at
    if number is not None:
        value = float(number) if re.search(r"[.eE]", number) else int(number)
        # a missing comma makes a subtraction of two values, and moves up what follows: _psy_tone_adj_other and _psy_tone_adj_long have "-7  -3" for their settings 4 and 5
        m = TOKEN.match(text, at)
        if m.group(2) and m.group(2)[0] in "+-":
            rest, at = initializer(text, at)
            value += rest
        return value, at
    if other == "&":
        return initializer(text, at)
    if other == "(":                    # a cast
        at = text.index(")", at) + 1
        return initializer(text, at)
    if other == "-":                    # a sign apart from its number
        value, at = initializer(text, at)
        return -value, at
    assert other == "{", (other, text[at - 40:at + 40])
    values = []
    while True:
        m = TOKEN.match(text, at)
        if m.group(3) == "}":
            return values, m.end()
        if m.group(3) == ",":
            at = m.end()
            continue
        value, at = initializer(text, at)
        values.append(value)


def read(root):
    found = {}
    paths = [os.path.join(root, "lib", n) for n in ("vorbisenc.c", "masking.h", "window.c")]
    for folder, _, names in os.walk(os.path.join(root, "lib")):
        if os.path.basename(folder) in ("modes", "coupled", "uncoupled", "floor"):
            paths += [os.path.join(folder, n) for n in names if n.endswith(".h")]
    for path in paths:
        with open(path, encoding="latin-1") as f:
            text = f.read()
        text = re.sub(r"/\*.*?\*/", " ", text, flags=re.S)
        text = re.sub(r"^\s*#.*$", "", text, flags=re.M)
        for m in DEFINITION.finditer(text):
            value, end = initializer(text, m.end())
            assert text[end:].lstrip().startswith(";"), (path, m.group(2))
            assert m.group(2) not in found, m.group(2)
            if m.group(1) == "vp_adjblock":                 # int block[P_BANDS]: C fills up with 0
                value = [[band + [0] * (17 - len(band)) for band in block] for block in value]
            found[m.group(2)] = (m.group(1), m.group(3), value)
    return found


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    found = read(sys.argv[1])
    books, numbers = [], {}

    def lookup(value, kind=None):
        """The definition behind a pointer, or the value itself."""
        if isinstance(value, Name):
            t, _, value = found[value]
            assert kind is None or t == kind, (t, kind)
        return value

    def padded(values, *sizes):
        """A C array: what an initializer leaves out is 0."""
        values = list(values)
        assert len(values) <= sizes[0], (len(values), sizes)
        if len(sizes) == 1:
            return values + [0] * (sizes[0] - len(values))
        return [padded(v, *sizes[1:]) for v in values] + [padded([], *sizes[1:]) for _ in range(sizes[0] - len(values))]

    def book(value):
        if value is None or value == 0:
            return -1
        assert isinstance(value, Name), value
        if value not in numbers:
            dim, entries, lengths, maptype, q_min, q_delta, quant, sequence, quantlist, _ = padded(found[value][2], 10)
            lengths = lookup(lengths, "char")
            quantlist = None if quantlist in (None, 0) else lookup(quantlist, "long")
            assert found[value][0] == "static_codebook" and len(lengths) == entries, (value, len(lengths), entries)
            if maptype == 1:
                n = int(math.floor(entries ** (1 / dim)))
                while (n + 1) ** dim <= entries:
                    n += 1
                while n ** dim > entries:
                    n -= 1
                assert len(quantlist) == n, (value, len(quantlist), n)
            else:
                assert maptype == 0 and quantlist is None, value
            numbers[value] = len(books)
            books.append([dim, bytes(lengths), maptype, q_min, q_delta, quant, sequence, quantlist])
        return numbers[value]

    def bookblock(value):
        return None if value in (None, 0) else [[book(b) for b in row] for row in padded_books(lookup(value, "static_bookblock"))]

    def padded_books(value):
        rows = value[0]                                                     # the struct's one member
        return [list(r) + [0] * (4 - len(r)) if isinstance(r, list) else [r, 0, 0, 0] for r in rows] + [[0] * 4] * (12 - len(rows))

    def residue(value):
        begin, end, grouping, partitions, partvals, groupbook, _, _, metric1, metric2 = lookup(value, "vorbis_info_residue0")
        return [begin, end, grouping, partitions, partvals, groupbook, padded(metric1, 64), padded(metric2, 64)]

    def mapping(value):
        out = []
        for submaps, mux, floors, residues, steps, mag, ang in (padded(m, 7) for m in lookup(value, "vorbis_info_mapping0")):
            zero = lambda v, n: padded(v if isinstance(v, list) else [], n)
            out.append([submaps, zero(mux, 256), zero(floors, 16), zero(residues, 16), steps, zero(mag, 256), zero(ang, 256)])
        return out

    def maps(value):
        out = []
        for m, res in lookup(value, "vorbis_mapping_template"):
            templates = [[t[0], t[1], t[2], residue(t[3]), book(t[4]), book(t[5]), bookblock(t[6]), bookblock(t[7])] for t in lookup(res, "vorbis_residue_template")]
            out.append([mapping(m), templates])
        return out

    def floor(value):
        partitions, classes, dims, subs, class_book, subbook, mult, posts, *rest = padded(value, 14)
        subbook = [padded(r, 8) for r in subbook] + [[0] * 8] * (16 - len(subbook))
        return [partitions, padded(classes, 31), padded(dims, 16), padded(subs, 16), padded(class_book, 16), subbook, mult, padded(posts, 65), *map(float, rest[:5]), rest[5]]

    def psy_global(value):
        lines, pre, post, stretch, energy, ampmax, pkhz, limit, prepoint, postpoint, lowpass = value
        one = lambda v: padded(v, 15)
        return [lines, padded(pre, 7), padded(post, 7), stretch, energy, ampmax, one(pkhz), padded(limit, 2, 15), one(prepoint), one(postpoint), padded(lowpass, 2, 15)]

    def template(name):
        f = found[name][2]
        arrays = lambda v: lookup(v) if v not in (None, 0) else None
        assert len(f) == 37, (name, len(f))
        out = [f[0], arrays(f[1]), arrays(f[2]), f[3], f[4], f[5], arrays(f[6]), arrays(f[7])]
        out += [[[*att, boost, decay] for att, boost, decay in lookup(f[8], "att3")]]
        out += [arrays(f[9]), arrays(f[10])]
        structs = lambda v, kind, one: None if v in (None, 0) else [one(b[0]) for b in lookup(v, kind)]
        out += [structs(v, "vp_adjblock", lambda b: padded(b, 17)) for v in f[11:14]]
        out += [lookup(f[14], "noiseguard")]
        out += [structs(v, "noise3", lambda b: [padded(curve, 17) for curve in b]) for v in f[15:19]]
        out += [arrays(f[19]), structs(f[20], "compandblock", lambda b: padded(b, 40)), arrays(f[21]), arrays(f[22])]
        out += [[arrays(v) for v in f[23]], [arrays(v) for v in f[24]], arrays(f[25]), arrays(f[26]), arrays(f[27]), arrays(f[28])]
        out += [[psy_global(g) for g in lookup(f[29], "vorbis_info_psy_global")], arrays(f[30])]
        out += [None if f[31] in (None, 0) else [[padded(v, 15) for v in m] for m in lookup(f[31], "adj_stereo")]]
        out += [[[book(b) for b in lookup(v)] for v in lookup(f[32])], [floor(v) for v in lookup(f[33], "vorbis_info_floor1")], f[34], [lookup(v) for v in lookup(f[35])], maps(f[36])]
        return out

    templates = [template(name) for name in SETUPS]
    psy = found["_psy_info_template"][2]
    ath, tonemasks = found["ATH"][2], found["tonemasks"][2]
    assert len(ath) == 88 and [len(tonemasks), len(tonemasks[0]), len(tonemasks[0][0])] == [17, 6, 56], len(ath)

    bits = lambda v: struct.unpack("<i", struct.pack("<f", v))[0]
    windows, place = [], 0
    for n in (64, 128, 256, 512, 1024, 2048, 4096, 8192):
        table = found[f"vwin{n}"][2]
        for i, v in enumerate(table):
            s = math.sin((i + .5) / len(table) * (math.pi / 2))
            off = bits(v) - bits(math.sin(s * s * (math.pi / 2)))
            assert abs(off) < 1 << 15 and abs(v - math.sin(s * s * (math.pi / 2))) < 1e-7, (n, i, off)
            if off != 0:
                windows += [place, off]
            place += 1
    print("window values that differ from the formula:", len(windows) // 2, "of", place)

    out = bytearray()

    def write(v):
        if v is None:
            out.extend(b"N")
        elif isinstance(v, bytes):
            out.extend(b"B" + struct.pack("<i", len(v)) + v)
        elif isinstance(v, bool) or isinstance(v, int):
            out.extend(b"I" + struct.pack("<i", v))
        elif isinstance(v, float):
            out.extend(b"D" + struct.pack("<d", v))
        elif isinstance(v, tuple):
            out.extend(b"F" + struct.pack(f"<i{len(v)}f", len(v), *v))
        elif v and all(isinstance(x, int) for x in v):
            out.extend(b"A" + struct.pack(f"<i{len(v)}i", len(v), *v))
        elif v and all(isinstance(x, (int, float)) for x in v):
            out.extend(b"R" + struct.pack(f"<i{len(v)}d", len(v), *v))
        else:
            assert isinstance(v, list), v
            out.extend(b"L" + struct.pack("<i", len(v)))
            for x in v:
                write(x)

    write([books, templates, psy, tuple(ath), tuple(x for a in tonemasks for b in a for x in b), windows])
    with open(OUT, "wb") as f:
        f.write(gzip.compress(bytes(out), 9, mtime=0))
    print(len(books), "codebooks of", sum(1 for t, _, _ in found.values() if t == "static_codebook"), ",", len(templates), "templates,", len(out), "B,", os.path.getsize(OUT), "B packed")


if __name__ == "__main__":
    main()

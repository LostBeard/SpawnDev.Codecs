#!/usr/bin/env python3
"""
Files of libjpeg-turbo's encoder for JpegEncoderGpu's options: 12 bits, lossless, arithmetic coding, every sampling, smoothing, scan scripts,
quantization tables, RGB, CMYK and YCCK. The encoder has to write the same bytes.

SpawnDev.Codecs.Demo.Shared/TestData/JpegEnc/<name>.jpg and manifest.tsv, one case a line:
  name, kind of picture, width, height, input, options, expected
The pictures are not stored: picture() below and JpegEncoderPicture in CodecsTestBase.JpegEncoderOptionsTests.cs compute the same samples.
  input      rgb8, rgb16 (full range, scaled to the file's bits), rgb<n>n (samples of n bits as they are), cmyk8, ycc8
  options    key=value, separated by ";", see OptionsOf in the test
  expected   "file", or for larger ones the length and the SHA-256

Run:   python -P scripts/images/make_jpeg_encoder_fixtures.py <folder with turbojpeg.dll and cjpeg>      (needs numpy + pillow)
libjpeg-turbo 3.2.2, official Windows package; plain CMYK and YCbCr input by Pillow 12.1.1 (libjpeg-turbo 3.1.3).
"""
import hashlib
import importlib.util
import io
import os
import sys
import tempfile

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("deep", os.path.join(HERE, "make_jpeg_deep_fixtures.py"))
deep = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deep)
OUT = os.path.join(os.path.dirname(os.path.dirname(HERE)), "SpawnDev.Codecs.Demo.Shared", "TestData", "JpegEnc")
LARGEST = 16000   # bytes; larger files are stored as a hash


def picture(kind, w, h):
    """h x w x 4 samples of 16 bits."""
    u = np.uint32
    y, x, c = np.meshgrid(np.arange(h, dtype=u), np.arange(w, dtype=u), np.arange(4, dtype=u), indexing="ij")
    n = x * u(374761393) + y * u(668265263) + c * u(2246822519) + u(12345)
    n = (n ^ (n >> u(13))) * u(1274126177)
    n = n ^ (n >> u(16))
    wave = np.abs(((x * (3 + c) + y * (2 + 2 * c) + c * 37) % 194).astype(np.int64) - 97) * 470
    edge = np.where((x // 13 + y // 11 + c) % 3 == 0, 15000, 0)
    noise = (n & 0xFFFF).astype(np.int64)
    if kind == "photo":
        v = wave + edge + (noise >> 5)
    elif kind == "flat":          # large even areas: long runs of empty blocks
        v = np.where((x // 40 + y // 24) % 5 == 0, wave, 9000 + 11000 * c.astype(np.int64))
    elif kind == "noise":
        v = noise
    elif kind == "dither":        # two levels, as smoothing is meant for
        v = np.where(noise < wave, 65535, 0)
    elif kind == "even":
        v = np.full(x.shape, 40000, np.int64)
    else:
        raise ValueError(kind)
    return np.minimum(v, 65535).astype(np.uint16)


def quant_table(t, most):
    """Table t of the option qt: 64 steps, row by row."""
    return [1 + (i * (t + 3) * 7 + t * 11) % most for i in range(64)]


def icc(n):
    return bytes((i * 7 + (i >> 8)) & 255 for i in range(n))


def script(text):
    """The option scans in cjpeg's notation: 0.1.2:0-63,0,0/..."""
    lines = []
    for s in text.split("/"):
        comps, rest = s.split(":")
        band, ah, al = rest.split(",")
        ss, se = band.split("-")
        lines.append(f"{' '.join(comps.split('.'))}: {ss}-{se}, {ah}, {al};")
    return "\n".join(lines) + "\n"


# name, kind, w, h, input, options; the options also say what libjpeg-turbo is told (cjpeg_args)
CASES = []


def case(name, options, kind="photo", w=75, h=61, input="rgb8"):
    CASES.append((name, kind, w, h, input, options))


# sampling
for s in ("440", "411", "441", "410"):
    case(f"sub{s}", f"q=80;sub={s}")
    case(f"sub{s}_progressive", f"q=80;sub={s};prog")
case("factors_2x2_1x2_2x1", "q=80;f=2x2,1x2,2x1")
case("factors_1x1_2x2_1x1", "q=80;f=1x1,2x2,1x1")
case("factors_3x1", "q=80;f=3x1,1x1,1x1")
case("factors_1x3", "q=80;f=1x3,1x1,1x3;opt")
case("factors_2x1_1x2", "q=80;f=2x1,1x2,1x2")
case("factors_4x2_2x1_1x2", "q=60;f=4x2,2x1,1x2;scans=0:0-63,0,0/1.2:0-63,0,0")      # 8 + 2 + 2 blocks: too many for one scan
case("factors_gray_2x2", "q=80;sub=gray;f=2x2;restart=7")
case("factors_1x1_all_2x2", "q=80;f=2x2,2x2,2x2;scans=0:0-63,0,0/1:0-63,0,0/2:0-63,0,0;restart=5")
for w, h in ((1, 1), (8, 8), (9, 17), (16, 1), (33, 31)):
    case(f"sub440_{w}x{h}", "q=70;sub=440", w=w, h=h)
    case(f"sub410_{w}x{h}", "q=70;sub=410;arith", w=w, h=h)

# smoothing
for s in (1, 30, 100):
    case(f"smooth{s}_420", f"q=75;smooth={s};sub=420", kind="dither")
case("smooth50_444", "q=75;smooth=50;sub=444", kind="dither")
case("smooth50_422", "q=75;smooth=50;sub=422", kind="dither", h=50)
case("smooth50_gray", "q=75;smooth=50;sub=gray", kind="dither")
case("smooth50_410", "q=75;smooth=50;sub=410", kind="dither", h=33)
case("smooth20_12bit", "q=75;smooth=20;sub=420;prec=12", kind="dither", input="rgb12n")
case("smooth50_1x1", "q=75;smooth=50;sub=420", kind="dither", w=1, h=1)
case("smooth50_17x3", "q=75;smooth=50;sub=420", kind="dither", w=17, h=3)

# quantization
case("quality3_16bit_tables", "q=3;baseline=0;sub=420")
case("quality1_16bit_tables_progressive", "q=1;baseline=0;sub=420;prog")
case("quality3_baseline", "q=3;sub=420")
case("quality90_20", "q=90;cq=20;sub=422")
case("tables_3", "qt=90,200,250;slots=0,1,2;sub=444")
case("tables_4_wide", "qt=90,2000,30000,3;slots=3,1,2;sub=420;opt")
case("tables_1", "qt=60;slots=0,0,0;sub=420")
case("quality1_12bit", "q=1;baseline=0;prec=12;sub=420", input="rgb12n")

# other colours
case("rgb", "q=85;colors=rgb")
case("rgb_optimized", "q=85;colors=rgb;opt")
case("rgb_progressive", "q=85;colors=rgb;prog")
case("rgb_arithmetic_progressive", "q=85;colors=rgb;prog;arith")
case("rgb_2x2", "q=85;colors=rgb;f=2x2,1x1,2x2")
case("cmyk", "q=85", input="cmyk8")
case("cmyk_optimized", "q=60;opt", input="cmyk8")
case("cmyk_progressive", "q=85;prog", input="cmyk8")
case("ycck_444", "q=85;colors=ycck;sub=444", input="cmyk8")
case("ycck_420", "q=85;colors=ycck;sub=420", input="cmyk8")
case("ycck_422_progressive", "q=85;colors=ycck;sub=422;prog", input="cmyk8")
case("ycck_440_arithmetic", "q=85;colors=ycck;sub=440;arith;restart=9", input="cmyk8")
case("ycck_411_optimized", "q=85;colors=ycck;sub=411;opt;rows=1", input="cmyk8")
case("ycc_420", "q=85;sub=420", input="ycc8")
case("ycc_444_progressive", "q=85;sub=444;prog", input="ycc8")

# 16-bit input
case("deep_input_8bit", "q=85;sub=420", input="rgb16")
case("deep_input_12bit", "q=85;sub=422;prec=12", input="rgb16")
case("8bit_input_12bit", "q=85;sub=444;prec=12", input="rgb8")

# 12 bits
for s in ("444", "422", "420", "gray"):
    case(f"12bit_{s}", f"q=85;prec=12;sub={s}", input="rgb12n")
case("12bit_progressive", "q=85;prec=12;sub=420;prog", input="rgb12n")
case("12bit_arithmetic", "q=85;prec=12;sub=420;arith", input="rgb12n")
case("12bit_arithmetic_progressive", "q=85;prec=12;sub=420;prog;arith;rows=2", input="rgb12n")
case("12bit_rgb", "q=85;prec=12;colors=rgb;restart=20", input="rgb12n")
case("12bit_q100_noise", "q=100;prec=12;sub=444", kind="noise", input="rgb12n")
case("12bit_q100_noise_progressive", "q=100;prec=12;sub=444;prog", kind="noise", input="rgb12n")
case("12bit_q100_noise_arithmetic", "q=100;prec=12;sub=444;arith", kind="noise", input="rgb12n")

# arithmetic coding
for s in ("444", "422", "420", "gray"):
    case(f"arithmetic_{s}", f"q=85;arith;sub={s}")
    case(f"arithmetic_progressive_{s}", f"q=85;arith;prog;sub={s}")
case("arithmetic_restart", "q=85;arith;sub=420;restart=3")
case("arithmetic_progressive_restart", "q=85;arith;prog;sub=420;rows=1")
case("arithmetic_flat", "q=85;arith;prog;sub=420", kind="flat", w=200, h=150)
case("arithmetic_even", "q=85;arith;sub=420", kind="even", w=130, h=90)
case("arithmetic_q100_noise", "q=100;arith;sub=444", kind="noise")
case("arithmetic_q100_noise_progressive", "q=100;arith;prog;sub=444", kind="noise")
case("arithmetic_2560_segments", "q=70;arith;sub=444;restart=1", kind="flat", w=512, h=320)
case("arithmetic_16bit_tables", "q=2;baseline=0;arith;sub=420")

# scan scripts
case("scans_one_each", "q=85;sub=420;scans=0:0-63,0,0/1:0-63,0,0/2:0-63,0,0")
case("scans_one_each_optimized", "q=85;sub=420;opt;scans=0:0-63,0,0/1:0-63,0,0/2:0-63,0,0;rows=2")
case("scans_two", "q=85;sub=422;scans=0.2:0-63,0,0/1:0-63,0,0")
case("scans_arithmetic", "q=85;sub=420;arith;scans=1.2:0-63,0,0/0:0-63,0,0")
DEEP = "0.1.2:0-0,0,3/0:1-1,0,0/0:2-9,0,4/0:10-63,0,3/1:1-63,0,2/2:1-20,0,1/2:21-63,0,1/0.1.2:0-0,3,2/0:2-9,4,3/0:2-9,3,2/0:10-63,3,2/" \
       "0:2-63,2,1/1:1-63,2,1/0.1.2:0-0,2,1/1:0-0,1,0/0.2:0-0,1,0/0:2-63,1,0/1:1-63,1,0/2:1-63,1,0"
case("scans_deep", f"q=92;sub=420;scans={DEEP}")
case("scans_deep_arithmetic", f"q=92;sub=420;arith;scans={DEEP};restart=11")
case("scans_deep_restart", f"q=92;sub=444;scans={DEEP};restart=11", kind="flat", w=120, h=90)
case("scans_incomplete", "q=85;sub=420;scans=0.1.2:0-0,0,2/0:1-20,0,3")

# progressive files with long runs of empty blocks
case("progressive_flat", "q=60;prog;sub=420", kind="flat", w=300, h=200)
case("progressive_even_420", "q=60;prog;sub=440", kind="even", w=300, h=200)

# lossless
for p in range(1, 8):
    case(f"lossless_{p}", f"lossless={p}")
    case(f"lossless_{p}_16bit", f"lossless={p},{p % 3};prec=16", input="rgb16n", w=40, h=33)
for bits in (2, 5, 7, 10, 12, 15):
    case(f"lossless_{bits}bit", f"lossless={bits % 7 + 1};prec={bits}", input=f"rgb{bits}n")
case("lossless_gray", "lossless=5;gray", input="gray8")
case("lossless_gray_16bit", "lossless=7;gray;prec=16", input="gray16")
case("lossless_point_7", "lossless=1,7")
case("lossless_point_all", "lossless=4,15;prec=16", input="rgb16n", w=40, h=33)
case("lossless_rows_1", "lossless=4;rows=1")
case("lossless_rows_3", "lossless=6;rows=3")
case("lossless_restart", "lossless=2;restart=150")
case("lossless_even", "lossless=1", kind="even", w=130, h=90)
case("lossless_flat", "lossless=7;rows=20", kind="flat", w=300, h=200)
case("lossless_noise_16bit", "lossless=1;prec=16;rows=7", kind="noise", input="rgb16n", w=300, h=200)
case("lossless_noise_16bit_4", "lossless=4;prec=16", kind="noise", input="rgb16n", w=300, h=200)
case("lossless_photo_large", "lossless=6;prec=12", input="rgb12n", w=700, h=500)
for w, h in ((1, 1), (1, 70), (70, 1), (64, 5), (65, 64), (128, 3)):
    case(f"lossless_{w}x{h}", "lossless=4", w=w, h=h)
    case(f"lossless_rows_{w}x{h}", "lossless=5;rows=1;prec=16", w=w, h=h, input="rgb16n")
case("lossless_scans", "scans=0:2-0,0,0/1.2:7-0,0,1")
case("lossless_scans_restart", "scans=0:4-0,0,2/1:1-0,0,0/2:5-0,0,3;rows=9")

# metadata
case("icc", "q=85;sub=420;icc=3000", w=20, h=20)
case("icc_two_segments", "q=85;sub=420;icc=70000", w=20, h=20)


def make(turbo, kind, w, h, input, options):
    o = dict((p.split("=", 1) + [""])[:2] for p in options.split(";"))
    bits = int(o.get("prec", 8))
    v = picture(kind, w, h)
    if input.startswith("gray"):
        v = np.repeat(v[..., 1:2], 4, axis=2)
        input = input.replace("gray", "rgb")
    deep_in = v.astype(np.int64)
    if input.endswith("n"):
        n = int(input[3:-1])
        assert n == bits
        a = deep_in >> (16 - n)
    else:
        full = 65535 if input == "rgb16" else 255
        src = deep_in if full == 65535 else deep_in >> 8
        a = (src * ((1 << bits) - 1) + full // 2) // full
    q = int(o.get("q", 50 if "qt" in o else 75))
    sub = o.get("sub", "420")

    if input == "cmyk8" and o.get("colors") == "ycck":
        p = {"QUALITY": q, "SUBSAMP": {"444": deep.S444, "422": deep.S422, "420": deep.S420, "440": deep.S440, "411": deep.S411}[sub]}
        p.update({k: 1 for k, n in (("OPTIMIZE", "opt"), ("PROGRESSIVE", "prog"), ("ARITHMETIC", "arith")) if n in o})
        if "restart" in o:
            p["RESTARTBLOCKS"] = int(o["restart"])
        if "rows" in o:
            p["RESTARTROWS"] = int(o["rows"])
        return turbo.compress(a, 8, **p)
    if input in ("cmyk8", "ycc8"):
        # Pillow stores CMYK inverted
        im = Image.fromarray((255 - a if input == "cmyk8" else a[..., :3]).astype(np.uint8), "CMYK" if input == "cmyk8" else "YCbCr")
        f = io.BytesIO()
        kw = {} if input == "cmyk8" else {"subsampling": {"444": 0, "422": 1, "420": 2}[sub]}
        im.save(f, "JPEG", quality=q, optimize="opt" in o, progressive="prog" in o, **kw)
        return f.getvalue()

    with tempfile.TemporaryDirectory() as t:
        def file(name, data):
            p = os.path.join(t, name)
            with open(p, "wb") as f:
                f.write(data)
            return p

        args = []
        gray = "gray" in o or sub == "gray"
        lossless = "lossless" in o
        if lossless:
            args += ["-lossless", o["lossless"]]
        elif not (o.get("scans", "").split("-")[0][-1:] not in ("", "0") and o["scans"].split("-")[1].startswith("0,")):
            args += ["-quality", f"{q},{o['cq']}" if "cq" in o else str(q)]
            factors = o.get("f")
            if not factors and not gray and o.get("colors") != "rgb":
                factors = {"444": "1x1", "422": "2x1", "420": "2x2", "440": "1x2", "411": "4x1", "441": "1x4", "410": "4x2"}[sub] + ",1x1,1x1"
            if o.get("colors") == "rgb":
                args.append("-rgb")
            if gray:
                args.append("-grayscale")
            if factors:
                args += ["-sample", factors]
        if o.get("baseline") != "0" and not lossless and "qt" not in o:
            args.append("-baseline")
        for k, n in (("-optimize", "opt"), ("-progressive", "prog"), ("-arithmetic", "arith")):
            if n in o:
                args.append(k)
        if "smooth" in o:
            args += ["-smooth", o["smooth"]]
        if "restart" in o:
            args += ["-restart", o["restart"] + "B"]
        if "rows" in o:
            args += ["-restart", o["rows"]]
        if "qt" in o:
            tables = [quant_table(k, int(m)) for k, m in enumerate(o["qt"].split(","))]
            args += ["-qtables", file("q.txt", "\n\n".join(" ".join(map(str, x)) for x in tables).encode()), "-qslots", o["slots"]]
        if "icc" in o:
            args += ["-icc", file("p.icc", icc(int(o["icc"])))]
        src = a[..., 0] if lossless and gray else a[..., :3]
        return turbo.cjpeg(src, bits, args, script(o["scans"]) if "scans" in o else None)


def main():
    turbo = deep.Turbo(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    rows, total = [], 0
    for c in CASES:
        name, kind, w, h, input, options = c
        data = make(turbo, kind, w, h, input, options)
        # what it is, and that libjpeg-turbo itself reads it
        if name != "scans_incomplete":
            turbo.decompress(data)
        sof = next(m for m in markers(data) if 0xC0 <= m[0] <= 0xCF and m[0] not in (0xC4, 0xC8, 0xCC))
        if len(data) > LARGEST:
            expected = f"{len(data)} {hashlib.sha256(data).hexdigest()}"
        else:
            expected = "file"
            with open(os.path.join(OUT, name + ".jpg"), "wb") as f:
                f.write(data)
            total += len(data)
        rows.append("\t".join([name, kind, str(w), str(h), input, options, expected]))
        print(f"{name:40s} {len(data):7d} B  SOF{sof[0] - 0xC0} {sof[1][0]} bits, {sof[1][5]} components, factors {[hex(b) for b in sof[1][7::3]]}, "
              f"{sum(m[0] == 0xDA for m in markers(data))} scans")
    with open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(rows), "cases,", total, "bytes of files")


def markers(d):
    out, at = [], 2
    while at < len(d):
        assert d[at] == 0xFF, at
        m = d[at + 1]
        if m == 0xD9:
            break
        n = int.from_bytes(d[at + 2:at + 4], "big")
        out.append((m, d[at + 4:at + 2 + n]))
        at += 2 + n
        if m == 0xDA:
            while d[at] != 0xFF or d[at + 1] == 0 or 0xD0 <= d[at + 1] <= 0xD7:
                at += 1
    return out


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Generates the JPEG decoder fixtures that Pillow can neither write nor give all bits of: arithmetic coding, 12-bit samples,
lossless files of 2 to 16 bits, a height given by a DNL marker, and 8-bit files decoded with 12 bits.
SpawnDev.Codecs.Demo.Shared/TestData/Jpeg/deep_<name>.jpg plus the truth, always from libjpeg-turbo's own decoder:

  .rgba8     8-bit RGBA, for files of 8 bits (the test over all Pillow fixtures reads these too).
  .native    int32 width, height, bits, channels (little endian), then uint16 samples as the decoder returns them,
             channels interleaved (1 = gray, 3 = RGB; four components are converted to RGB with the formula of our 8-bit path).
  .sha256    of the RGBA8 pixels, for the larger pictures.

The files come from libjpeg-turbo's encoder (turbojpeg.dll, cjpeg) and, for what it does not write (other conditioning of the
arithmetic coder, subsampled lossless files, a scan for each component with its own predictor), from the small writers below;
those files are only used when libjpeg-turbo's decoder reads them without a warning.

Run:   python -P scripts/images/make_jpeg_deep_fixtures.py <folder with turbojpeg.dll and cjpeg>      (needs numpy + pillow)
libjpeg-turbo 3.2.2, official Windows package.
"""
import ctypes
import hashlib
import importlib.util
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_jpeg_fixtures", os.path.join(HERE, "make_jpeg_fixtures.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
OUT = base.OUT

# turbojpeg.h
TJ_COMPRESS, TJ_DECOMPRESS = 0, 1
(P_STOPONWARNING, P_BOTTOMUP, P_NOREALLOC, P_QUALITY, P_SUBSAMP, P_WIDTH, P_HEIGHT, P_PRECISION, P_COLORSPACE, P_FASTUPSAMPLE,
 P_FASTDCT, P_OPTIMIZE, P_PROGRESSIVE, P_SCANLIMIT, P_ARITHMETIC, P_LOSSLESS, P_LOSSLESSPSV, P_LOSSLESSPT, P_RESTARTBLOCKS,
 P_RESTARTROWS) = range(20)
PF_RGB, PF_GRAY, PF_CMYK = 0, 6, 11
CS_RGB, CS_YCBCR, CS_GRAY, CS_CMYK, CS_YCCK = range(5)
S444, S422, S420, SGRAY, S440, S411 = range(6)


class Turbo:
    def __init__(self, folder):
        self.folder = folder
        d = self.d = ctypes.CDLL(os.path.join(folder, "turbojpeg.dll"))
        d.tj3Init.restype = ctypes.c_void_p
        d.tj3GetErrorStr.restype = ctypes.c_char_p
        d.tj3GetErrorStr.argtypes = [ctypes.c_void_p]
        d.tj3Set.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
        d.tj3Get.argtypes = [ctypes.c_void_p, ctypes.c_int]
        d.tj3Destroy.argtypes = [ctypes.c_void_p]
        d.tj3Free.argtypes = [ctypes.c_void_p]
        d.tj3DecompressHeader.argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t]
        for n in (8, 12, 16):
            getattr(d, f"tj3Compress{n}").argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                                       ctypes.c_int, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_size_t)]
            getattr(d, f"tj3Decompress{n}").argtypes = [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_void_p,
                                                         ctypes.c_int, ctypes.c_int]

    def check(self, h, r, what):
        if r != 0:
            raise RuntimeError(f"{what}: {self.d.tj3GetErrorStr(h).decode()}")

    def compress(self, a, bits=8, **params):
        """a: h x w (gray), h x w x 3 (RGB) or h x w x 4 (CMYK). params: names of P_ constants."""
        fam = 8 if bits <= 8 else 12 if bits <= 12 else 16
        a = np.ascontiguousarray(a.astype({8: np.uint8, 12: np.int16, 16: np.uint16}[fam]))
        pf = PF_GRAY if a.ndim == 2 else PF_RGB if a.shape[2] == 3 else PF_CMYK
        h = self.d.tj3Init(TJ_COMPRESS)
        p = {"SUBSAMP": SGRAY if a.ndim == 2 else S444, "QUALITY": 90, "PRECISION": bits}
        p.update(params)
        for k, v in p.items():
            self.check(h, self.d.tj3Set(h, globals()["P_" + k], v), f"tj3Set {k}={v}")
        buf, size = ctypes.c_void_p(), ctypes.c_size_t()
        self.check(h, getattr(self.d, f"tj3Compress{fam}")(h, a.ctypes.data, a.shape[1], 0, a.shape[0], pf,
                                                          ctypes.byref(buf), ctypes.byref(size)), "compress")
        r = ctypes.string_at(buf, size.value)
        self.d.tj3Free(buf)
        self.d.tj3Destroy(h)
        return r

    def decompress(self, data, bits=None):
        """The decoded samples (h x w x channels, uint16) and their precision; a warning counts as an error."""
        h = self.d.tj3Init(TJ_DECOMPRESS)
        try:
            self.check(h, self.d.tj3Set(h, P_STOPONWARNING, 1), "tj3Set")
            self.check(h, self.d.tj3DecompressHeader(h, data, len(data)), "header")
            w, hh = self.d.tj3Get(h, P_WIDTH), self.d.tj3Get(h, P_HEIGHT)
            cs = self.d.tj3Get(h, P_COLORSPACE)
            bits = bits or self.d.tj3Get(h, P_PRECISION)
            fam = 8 if bits <= 8 else 12 if bits <= 12 else 16
            ch, pf = {CS_GRAY: (1, PF_GRAY), CS_CMYK: (4, PF_CMYK), CS_YCCK: (4, PF_CMYK)}.get(cs, (3, PF_RGB))
            a = np.zeros((hh, w, ch), {8: np.uint8, 12: np.int16, 16: np.uint16}[fam])
            self.check(h, getattr(self.d, f"tj3Decompress{fam}")(h, data, len(data), a.ctypes.data, 0, pf), "decompress")
            return a.astype(np.uint16), bits
        finally:
            self.d.tj3Destroy(h)

    def cjpeg(self, a, bits, args, scans=None):
        """cjpeg on a PPM / PGM."""
        mx = (1 << bits) - 1
        with tempfile.TemporaryDirectory() as t:
            src = os.path.join(t, "in.pnm")
            with open(src, "wb") as f:
                f.write(b"%s %d %d %d\n" % (b"P5" if a.ndim == 2 else b"P6", a.shape[1], a.shape[0], mx))
                f.write(a.astype(np.uint8 if mx < 256 else ">u2").tobytes())
            cmd = [os.path.join(self.folder, "cjpeg"), "-precision", str(bits)] + args
            if scans:
                with open(os.path.join(t, "scans.txt"), "w") as f:
                    f.write(scans)
                cmd += ["-scans", os.path.join(t, "scans.txt")]
            r = subprocess.run(cmd + [src], capture_output=True)
            notes = (b"Smoothing not supported with nonstandard", b"Caution: quantization tables are too coarse for baseline")
            if r.returncode != 0 or (r.stderr and not any(n in r.stderr for n in notes)):
                raise RuntimeError(f"cjpeg {args}: {r.stderr.decode()}")
            return r.stdout


# ---------------------------------------------------------------------------------------------------------------
# Pictures of more than 8 bits
# ---------------------------------------------------------------------------------------------------------------

def deep(w, h, seed, bits):
    """The synthetic photograph of the 8-bit fixtures with every bit below the eighth in use."""
    rng = np.random.default_rng(seed + 1000)
    a = base.photo(w, h, seed).astype(np.float64) + rng.uniform(-0.5, 0.5, (h, w, 3))
    return np.clip(np.round(a * ((1 << bits) - 1) / 255), 0, (1 << bits) - 1).astype(np.uint16)


def deep_gray(w, h, seed, bits):
    return deep(w, h, seed, bits)[:, :, 1]


# ---------------------------------------------------------------------------------------------------------------
# Lossless writer: any sampling, precision, predictor (one for each scan), point transform, restart interval in rows
# ---------------------------------------------------------------------------------------------------------------

def lossless_encode(planes, samp, width, height, bits, psv, pt=0, restart_rows=0, separate=False, jfif=False, ids=None):
    """planes: one uint16 plane a component of its own size (rounded up); psv: a number, or one a component with separate scans."""
    nc = len(planes)
    maxh, maxv = max(h for h, _ in samp), max(v for _, v in samp)
    ids = ids or list(range(1, nc + 1))
    out = bytearray(b"\xff\xd8")
    if jfif:
        out += base.seg(0xE0, b"JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00")
    sof = bytes([bits]) + struct.pack(">HH", height, width) + bytes([nc])
    for c in range(nc):
        sof += bytes([ids[c], (samp[c][0] << 4) | samp[c][1], 0])
    out += base.seg(0xC3, sof)
    # all 17 categories with 5-bit codes
    bits_, vals = [0, 0, 0, 0, 17] + [0] * 11, list(range(17))
    out += base.seg(0xC4, bytes([0]) + bytes(bits_) + bytes(vals))
    codes = base.huff_codes(bits_, vals)

    scans = [[c] for c in range(nc)] if separate else [list(range(nc))]
    for si, cis in enumerate(scans):
        sel = psv[si] if isinstance(psv, (list, tuple)) else psv
        mh, mv = (1, 1) if len(cis) == 1 else (maxh, maxv)
        w1, h1 = (planes[cis[0]].shape[1], planes[cis[0]].shape[0]) if len(cis) == 1 else (width, height)
        mx, my = -(-w1 // mh), -(-h1 // mv)
        out += base.seg(0xDD, struct.pack(">H", restart_rows * mx))
        out += base.seg(0xDA, bytes([len(cis)]) + b"".join(bytes([ids[c], 0]) for c in cis) + bytes([sel, 0, pt]))
        diffs = {}
        for c in cis:
            p = planes[c].astype(np.int64) >> pt
            ph, pw = p.shape
            v = 1 if len(cis) == 1 else samp[c][1]
            d = np.zeros((ph, pw), np.int64)
            for y in range(ph):
                first = y == 0 or (restart_rows and y % (restart_rows * v) == 0)
                for x in range(pw):
                    a = p[y, x - 1] if x else 0
                    b = p[y - 1, x] if y else 0
                    q = p[y - 1, x - 1] if x and y else 0
                    if x == 0:
                        e = 1 << (bits - pt - 1) if first else b
                    elif first:
                        e = a
                    else:
                        e = [0, a, b, q, a + b - q, a + ((b - q) >> 1), b + ((a - q) >> 1), (a + b) >> 1][sel]
                    d[y, x] = (p[y, x] - e) & 0xFFFF
            diffs[c] = d
        bw = base.BitWriter()
        rst = 0
        for row in range(my):
            if restart_rows and row and row % restart_rows == 0:
                bw.flush()
                out += bw.out + bytes([0xFF, 0xD0 + (rst & 7)])
                rst += 1
                bw = base.BitWriter()
            for col in range(mx):
                for c in cis:
                    h, v = (1, 1) if len(cis) == 1 else samp[c]
                    d = diffs[c]
                    for by in range(v):
                        for bx in range(h):
                            y, x = row * v + by, col * h + bx
                            e = int(d[y, x]) if y < d.shape[0] and x < d.shape[1] else 0       # (dummy samples: anything)
                            if e >= 0x8000:
                                e -= 0x10000
                            if e == -0x8000:
                                bw.put(*codes[16])
                                continue
                            s = abs(e).bit_length()
                            bw.put(*codes[s])
                            if s:
                                bw.put(e if e > 0 else e + (1 << s) - 1, s)
        bw.flush()
        out += bw.out
    return bytes(out + b"\xff\xd9")


# ---------------------------------------------------------------------------------------------------------------
# Sequential arithmetic writer with free conditioning and table numbers (T.81 D.1, F.1.4)
# ---------------------------------------------------------------------------------------------------------------

class ArithWriter:
    """The encoder of T.81 D.1 with Python's integers: the code register keeps every bit, so there are no carries to stack."""

    def __init__(self, table):
        self.t = table
        self.a, self.c, self.shift = 0x10000, 0, 0

    def put(self, st, i, bit):
        s = st[i]
        qe, lps, mps, sw = self.t[s & 0x7F]
        self.a -= qe
        if bit != s >> 7:
            if self.a >= qe:
                self.c += self.a
                self.a = qe
            st[i] = ((s & 0x80) ^ (0x80 if sw else 0)) | lps
        else:
            if self.a >= 0x8000:
                return
            if self.a < qe:
                self.c += self.a
                self.a = qe
            st[i] = (s & 0x80) | mps
        while self.a < 0x8000:
            self.a <<= 1
            self.c <<= 1
            self.shift += 1

    def finish(self):
        # the value in [c, c + a) with the most trailing zeros (D.1.8), then the bits after the point: 16 + shift of them
        t = (self.c + self.a - 1) & ~0xFFFF
        self.c = t + 0x8000 if t < self.c else t
        n = 16 + self.shift
        c = self.c << (-n % 8)
        n += -n % 8
        raw = c.to_bytes(n // 8 + 1, "big")
        assert raw[0] == 0, "the first interval is one"
        raw = raw[1:].rstrip(b"\x00")
        return raw.replace(b"\xff", b"\xff\x00")


def arith_table(path_of_kernels):
    """Table D.2 out of the decoder's source (it was compared with jaricom.c)."""
    import re
    s = open(path_of_kernels, encoding="utf-8").read()
    s = s[s.index("int[] t ="):s.index("if (t.Length")]
    v = [int(x, 0) for x in re.findall(r"0x[0-9a-f]+|\b\d+\b", s[s.index("{"):])]
    return [tuple(v[i:i + 4]) for i in range(0, len(v), 4)]


def arith_block(e, dc, ac, fixed, coef, pred, ctx, lu, kx):
    """One block (zigzag order); returns the new predictor and context."""
    L, U = lu
    v = coef[0] - pred
    if v == 0:
        e.put(dc, ctx, 0)
        ctx = 0
    else:
        e.put(dc, ctx, 1)
        neg = v < 0
        e.put(dc, ctx + 1, int(neg))
        i = ctx + 2 + int(neg)
        ctx = 8 if neg else 4
        v = abs(v) - 1
        m = 0
        if v:
            e.put(dc, i, 1)
            m, i, v2 = 1, 20, v >> 1
            while v2:
                e.put(dc, i, 1)
                m <<= 1
                i += 1
                v2 >>= 1
        e.put(dc, i, 0)
        if m < (1 << L) >> 1:
            ctx = 0
        elif m > (1 << U) >> 1:
            ctx += 8
        m >>= 1
        while m:
            e.put(dc, i + 14, int(bool(v & m)))
            m >>= 1
    last = max([k for k in range(64) if coef[k] and k] or [0])
    k = 1
    while k <= last:
        i = 3 * (k - 1)
        e.put(ac, i, 0)
        while coef[k] == 0:
            e.put(ac, i + 1, 0)
            i += 3
            k += 1
        e.put(ac, i + 1, 1)
        v = coef[k]
        e.put(fixed, 0, int(v < 0))
        i += 2
        v = abs(v) - 1
        m = 0
        if v:
            e.put(ac, i, 1)
            m, v2 = 1, v >> 1
            if v2:
                e.put(ac, i, 1)
                m, i = 2, 189 if k <= kx else 217
                v2 >>= 1
                while v2:
                    e.put(ac, i, 1)
                    m <<= 1
                    i += 1
                    v2 >>= 1
        e.put(ac, i, 0)
        m >>= 1
        while m:
            e.put(ac, i + 14, int(bool(v & m)))
            m >>= 1
        k += 1
    if k <= 63:
        e.put(ac, 3 * (k - 1), 1)
    return coef[0], ctx


def arith_encode(table, planes, samp, width, height, quality, sel, dcond, acond, restart=0):
    """sel: (DC table, AC table) a component; dcond: table -> (L, U); acond: table -> Kx."""
    # the headers and coefficients of the Huffman writer
    coefs = {}

    def grab(bw, coef, pred, *_):
        grab.blocks.append(coef)
        return coef[0]
    keep, base.encode_block = base.encode_block, grab
    grab.blocks = []
    try:
        d = base.mini_encode(planes, samp, width, height, quality=quality, omit=("dht",))
    finally:
        base.encode_block = keep
    sos = d.index(b"\xff\xda")
    sof = d.index(b"\xff\xc0")
    out = bytearray(d[:sof]) + b"\xff\xc9" + d[sof + 2:sos]
    cond = b"".join(bytes([t, (u << 4) | l]) for t, (l, u) in sorted(dcond.items()))
    cond += b"".join(bytes([0x10 | t, k]) for t, k in sorted(acond.items()))
    out += base.seg(0xCC, cond)
    if restart:
        out += base.seg(0xDD, struct.pack(">H", restart))
    nc = len(planes)
    out += base.seg(0xDA, bytes([nc]) + b"".join(bytes([c + 1, (sel[c][0] << 4) | sel[c][1]]) for c in range(nc)) + bytes([0, 63, 0]))
    per_mcu = [c for c in range(nc) for _ in range(samp[c][0] * samp[c][1])]
    n = len(grab.blocks) // len(per_mcu)
    it = iter(grab.blocks)
    for m in range(n):
        if m == 0 or (restart and m % restart == 0):
            if m:
                out += e.finish() + bytes([0xFF, 0xD0 + ((m // restart - 1) & 7)])
            e = ArithWriter(table)
            dc = {t: [0] * 64 for t in range(4)}
            ac = {t: [0] * 256 for t in range(4)}
            fixed = [113]
            pred, ctx = [0] * nc, [0] * nc
        for c in per_mcu:
            td, ta = sel[c]
            pred[c], ctx[c] = arith_block(e, dc[td], ac[ta], fixed, next(it), pred[c], ctx[c], dcond.get(td, (0, 1)), acond.get(ta, 5))
    out += e.finish()
    return bytes(out + b"\xff\xd9")


# ---------------------------------------------------------------------------------------------------------------
# Truth
# ---------------------------------------------------------------------------------------------------------------

def to_rgb(a, bits):
    """Four components (inverted CMYK) to RGB: R = K - round((max - C) * K / max), Pillow's formula at any precision."""
    if a.shape[2] != 4:
        return a
    mx = (1 << bits) - 1
    a = a.astype(np.int64)
    k = a[:, :, 3:]
    return (k - ((mx - a[:, :, :3]) * k + (mx >> 1)) // mx).astype(np.uint16)


names = []


def write(name, ext, data):
    with open(os.path.join(OUT, f"deep_{name}{ext}"), "wb") as f:
        f.write(data)


def put(tj, name, jpg, truth="native", bits=None, samples=None, sha=False):
    """samples: (array, bits) when the expected samples do not come from decoding this very file."""
    a, b = samples or tj.decompress(jpg, bits)
    a = to_rgb(a, b)
    write(name, ".jpg", jpg)
    names.append(name)
    if truth == "rgba8":
        assert b == 8, name
        rgba = np.full(a.shape[:2] + (4,), 255, np.uint8)
        rgba[:, :, :3] = a
        if sha:
            write(name, ".sha256", hashlib.sha256(rgba.tobytes()).hexdigest().encode())
        else:
            write(name, ".rgba8", rgba.tobytes())
    else:
        write(name, ".native", struct.pack("<4i", a.shape[1], a.shape[0], b, a.shape[2]) + a.astype("<u2").tobytes())
    print(f"{name}: {len(jpg)} bytes, {a.shape[1]}x{a.shape[0]}, {b} bits, {a.shape[2]} channels, {truth}")
    return a


def bad(tj, name, jpg, refused=True):
    if refused:
        try:
            tj.decompress(jpg)
            raise SystemExit(f"{name}: libjpeg-turbo reads it")
        except RuntimeError as ex:
            print(f"bad_{name}: {ex}")
    write("bad_" + name, ".jpg", jpg)
    names.append("bad_" + name)


def patch(d, at, b):
    return d[:at] + b + d[at + len(b):]


def main():
    tj = Turbo(sys.argv[1])
    for f in os.listdir(OUT):
        if f.startswith("deep_"):
            os.remove(os.path.join(OUT, f))
    table = arith_table(os.path.join(HERE, "..", "..", "SpawnDev.Codecs", "Images", "Jpeg", "JpegArithmeticKernels.cs"))
    photo, gray = base.photo, base.gray_photo

    # --- arithmetic coding, 8 bits -------------------------------------------------------------------------------
    A = dict(ARITHMETIC=1)
    put(tj, "arith_gray_37x29", tj.compress(gray(37, 29, 1), **A), "rgba8")
    put(tj, "arith_gray_1x1", tj.compress(gray(1, 1, 2), **A), "rgba8")
    for q in (1, 25, 100):
        put(tj, f"arith_c444_q{q}_33x17", tj.compress(photo(33, 17, 3), QUALITY=q, **A), "rgba8")
    noise = np.random.default_rng(4).integers(0, 2, (40, 48, 3)) * 255         # the largest coefficients there are
    put(tj, "arith_noise_q100_48x40", tj.compress(noise, QUALITY=100, **A), "rgba8")
    for s, nm in ((S422, "c422"), (S420, "c420"), (S440, "c440"), (S411, "c411")):
        put(tj, f"arith_{nm}_50x35", tj.compress(photo(50, 35, 5), SUBSAMP=s, **A), "rgba8")
    put(tj, "arith_rst_n3_c420_50x35", tj.compress(photo(50, 35, 6), SUBSAMP=S420, RESTARTBLOCKS=3, **A), "rgba8")
    put(tj, "arith_rst_n1_c444_50x35", tj.compress(photo(50, 35, 6), RESTARTBLOCKS=1, **A), "rgba8")
    put(tj, "arith_prog_gray_37x29", tj.compress(gray(37, 29, 7), PROGRESSIVE=1, **A), "rgba8")
    for s, nm in ((S444, "c444"), (S420, "c420")):
        for q in (30, 95):
            put(tj, f"arith_prog_{nm}_q{q}_50x35", tj.compress(photo(50, 35, 8), SUBSAMP=s, QUALITY=q, PROGRESSIVE=1, **A), "rgba8")
    put(tj, "arith_prog_noise_48x40", tj.compress(noise, QUALITY=100, PROGRESSIVE=1, **A), "rgba8")
    put(tj, "arith_prog_rst_n2_c420_50x35", tj.compress(photo(50, 35, 9), SUBSAMP=S420, PROGRESSIVE=1, RESTARTBLOCKS=2, **A), "rgba8")
    put(tj, "arith_scans_c444_50x35", tj.cjpeg(photo(50, 35, 10), 8, ["-arithmetic", "-quality", "92", "-sample", "1x1"],
        "0: 0-0, 0, 2;\n1 2: 0-0, 0, 2;\n0: 1-63, 0, 3;\n1: 1-20, 0, 0;\n1: 21-63, 0, 0;\n0: 1-63, 3, 2;\n2: 1-63, 0, 1;\n"
        "0 1 2: 0-0, 2, 1;\n0: 1-63, 2, 1;\n0 1 2: 0-0, 1, 0;\n2: 1-63, 1, 0;\n0: 1-63, 1, 0;\n"), "rgba8")
    put(tj, "arith_seq_scans_c420_50x35", tj.cjpeg(photo(50, 35, 11), 8, ["-arithmetic", "-quality", "85"], "0;\n1 2;\n"), "rgba8")
    cmyk = np.dstack([photo(33, 17, 12), gray(33, 17, 13)])
    put(tj, "arith_cmyk_33x17", tj.compress(cmyk, **A), "rgba8")
    samp = [(2, 2), (1, 1), (1, 1)]
    rgb = photo(50, 35, 14)
    planes = [base.cropped(p, 50, 35, *samp[i], 2, 2) for i, p in enumerate(base.sampled_planes(rgb, samp))]
    same = tj.decompress(base.mini_encode(planes, samp, 50, 35, quality=93))[0]
    for nm, sel, dcond, acond, rst in (
            ("default", [(0, 0), (1, 1), (1, 1)], {}, {}, 0),
            ("wide", [(0, 0), (1, 1), (1, 1)], {0: (2, 5), 1: (0, 0)}, {0: 20, 1: 1}, 0),
            ("four", [(2, 3), (3, 0), (1, 2)], {1: (3, 3), 2: (1, 4), 3: (15, 15)}, {0: 63, 2: 9, 3: 2}, 5)):
        a = put(tj, f"arith_dac_{nm}_c420_50x35", arith_encode(table, planes, samp, 50, 35, 93, sel, dcond, acond, rst), "rgba8")
        assert np.array_equal(a, same), nm                                      # the same coefficients as in the Huffman file
    big = photo(640, 480, 15, noise=2.0)
    put(tj, "big_arith_c420_640x480", tj.compress(big, SUBSAMP=S420, QUALITY=85, **A), "rgba8", sha=True)
    put(tj, "big_arith_prog_c444_640x480", tj.compress(big, QUALITY=75, PROGRESSIVE=1, RESTARTROWS=4, **A), "rgba8", sha=True)

    # --- 12 bits --------------------------------------------------------------------------------------------------
    put(tj, "b12_gray_37x29", tj.compress(deep_gray(37, 29, 20, 12), 12))
    for s, nm in ((S444, "c444"), (S422, "c422"), (S420, "c420"), (S440, "c440"), (S411, "c411")):
        put(tj, f"b12_{nm}_50x35", tj.compress(deep(50, 35, 21, 12), 12, SUBSAMP=s))
    for q in (5, 50, 100):
        put(tj, f"b12_c420_q{q}_33x17", tj.compress(deep(33, 17, 22, 12), 12, SUBSAMP=S420, QUALITY=q))
    put(tj, "b12_noise_q100_48x40", tj.compress(noise // 255 * 4095, 12, QUALITY=100))
    put(tj, "b12_noise_q3_48x40", tj.compress(noise // 255 * 4095, 12, QUALITY=3))
    put(tj, "b12_prog_c420_50x35", tj.compress(deep(50, 35, 23, 12), 12, SUBSAMP=S420, PROGRESSIVE=1))
    put(tj, "b12_prog_c444_q100_50x35", tj.compress(deep(50, 35, 23, 12), 12, QUALITY=100, PROGRESSIVE=1))
    put(tj, "b12_arith_c422_50x35", tj.compress(deep(50, 35, 24, 12), 12, SUBSAMP=S422, **A))
    put(tj, "b12_arith_prog_c444_50x35", tj.compress(deep(50, 35, 24, 12), 12, PROGRESSIVE=1, **A))
    put(tj, "b12_rst_n2_c420_50x35", tj.compress(deep(50, 35, 25, 12), 12, SUBSAMP=S420, RESTARTBLOCKS=2))
    put(tj, "b12_rgb_33x17", tj.compress(deep(33, 17, 26, 12), 12, COLORSPACE=CS_RGB))
    cmyk12 = np.dstack([deep(33, 17, 27, 12), deep_gray(33, 17, 28, 12)])
    put(tj, "b12_cmyk_33x17", tj.compress(cmyk12, 12, COLORSPACE=CS_CMYK))
    put(tj, "b12_ycck_33x17", tj.compress(cmyk12, 12, COLORSPACE=CS_YCCK))

    # --- 8-bit files decoded with 12 bits ---------------------------------------------------------------------------
    for nm, jpg in (("gray_37x29", tj.compress(gray(37, 29, 30), QUALITY=60)),
                    ("c420_50x35", tj.compress(photo(50, 35, 31), SUBSAMP=S420, QUALITY=70)),
                    ("c444_q100_33x17", tj.compress(photo(33, 17, 32), QUALITY=100)),
                    ("noise_48x40", tj.compress(noise, QUALITY=40, SUBSAMP=S422)),
                    ("prog_arith_c420_50x35", tj.compress(photo(50, 35, 33), SUBSAMP=S420, PROGRESSIVE=1, **A))):
        put(tj, f"raised_{nm}", jpg, bits=12)

    # --- lossless ---------------------------------------------------------------------------------------------------
    for psv in range(1, 8):
        put(tj, f"ll8_p{psv}_75x50", tj.compress(photo(75, 50, 40), LOSSLESS=1, LOSSLESSPSV=psv), "rgba8")
        a = deep(37, 40, 41, 16)
        assert np.array_equal(put(tj, f"ll16_p{psv}_37x40", tj.compress(a, 16, LOSSLESS=1, LOSSLESSPSV=psv)), a)
    for bits in (2, 3, 5, 7, 9, 10, 12, 13, 14, 15):
        put(tj, f"ll{bits}_gray_37x29", tj.compress(deep_gray(37, 29, 42, bits), bits, LOSSLESS=1, LOSSLESSPSV=4))
    for bits, pt in ((8, 1), (8, 7), (12, 3), (16, 1), (16, 15)):
        put(tj, f"ll{bits}_pt{pt}_33x17", tj.compress(deep(33, 17, 43, bits), bits, LOSSLESS=1, LOSSLESSPSV=6, LOSSLESSPT=pt))
    for rows in (1, 3):
        put(tj, f"ll16_rst_r{rows}_70x41", tj.compress(deep(70, 41, 44, 16), 16, LOSSLESS=1, LOSSLESSPSV=7, RESTARTROWS=rows))
    steps = (np.indices((40, 48)).sum(axis=0) % 2 * 32768).astype(np.uint16)     # differences of 32768: category 16
    steps[7:20] = np.random.default_rng(45).integers(0, 65536, (13, 48))
    for psv in (1, 4):
        put(tj, f"ll16_steps_p{psv}_48x40", tj.compress(steps, 16, LOSSLESS=1, LOSSLESSPSV=psv))
    for w, h in ((1, 1), (1, 70), (70, 1), (32, 32), (33, 64)):
        put(tj, f"ll10_gray_{w}x{h}", tj.compress(deep_gray(w, h, 46, 10), 10, LOSSLESS=1, LOSSLESSPSV=5))
    put(tj, "ll12_cmyk_33x17", tj.compress(cmyk12, 12, LOSSLESS=1, LOSSLESSPSV=2))
    for nm, samp in (("c420", [(2, 2), (1, 1), (1, 1)]), ("c422", [(2, 1), (1, 1), (1, 1)]), ("c440", [(1, 2), (1, 1), (1, 1)]),
                     ("mixed", [(1, 1), (2, 2), (2, 1)])):
        mh, mv = max(h for h, _ in samp), max(v for _, v in samp)
        w, h = 51, 35
        full = deep(w, h, 47, 14)
        pl = [full[::mv // v, ::mh // hh, i] for i, (hh, v) in enumerate(samp)]
        pl = [p[:-(-h * v // mv), :-(-w * hh // mh)] for p, (hh, v) in zip(pl, samp)]
        put(tj, f"ll14_{nm}_51x35", lossless_encode(pl, samp, w, h, 14, 4, restart_rows=5 if nm == "c420" else 0))
        if nm == "c420":
            put(tj, "ll14_scans_c420_51x35", lossless_encode(pl, samp, w, h, 14, [7, 1, 5], restart_rows=4, separate=True))
            put(tj, "ll14_scans_pt2_c420_51x35", lossless_encode(pl, samp, w, h, 14, [6, 2, 3], pt=2, separate=True))
    # A JFIF marker says YCbCr. libjpeg-turbo reads such a lossless file but refuses to convert it: the truth is the exact
    # formula (its own fixed-point factors) on the samples it decodes.
    for bits in (12, 16):
        full = deep(50, 35, 48, bits)
        pl = [full[:, :, i] for i in range(3)]
        raw = tj.decompress(lossless_encode(pl, [(1, 1)] * 3, 50, 35, bits, 7))[0]
        assert np.array_equal(raw, full)
        half, mx = 1 << (bits - 1), (1 << bits) - 1
        y, cb, cr = [full[:, :, i].astype(np.int64) for i in range(3)]
        cb, cr = cb - half, cr - half
        exact = np.dstack([y + ((91881 * cr + 32768) >> 16), y + ((-22554 * cb - 46802 * cr + 32768) >> 16),
                           y + ((116130 * cb + 32768) >> 16)]).clip(0, mx).astype(np.uint16)
        put(tj, f"ll{bits}_ycc_50x35", lossless_encode(pl, [(1, 1)] * 3, 50, 35, bits, 7, jfif=True), samples=(exact, bits))
    big16 = deep(320, 200, 49, 16)                                                # several launches a segment
    jpg = tj.compress(big16[:, :, 1], 16, LOSSLESS=1, LOSSLESSPSV=4)
    assert np.array_equal(tj.decompress(jpg)[0][:, :, 0], big16[:, :, 1])
    write("big_ll16_gray_320x200", ".jpg", jpg)
    write("big_ll16_gray_320x200", ".sha256", hashlib.sha256(big16[:, :, 1].astype("<u2").tobytes()).hexdigest().encode())
    print(f"big_ll16_gray_320x200: {len(jpg)} bytes, sha256 of the 16-bit samples")

    # --- the height after the first scan (libjpeg-turbo does not read these: the truth is the file with the height) ------
    for nm, d in (("c420", tj.compress(photo(50, 35, 50), SUBSAMP=S420)),
                  ("prog_c444", tj.compress(photo(50, 35, 51), PROGRESSIVE=1)),
                  ("arith_c444", tj.compress(photo(50, 35, 52), **A))):
        sof = next(i for i in range(len(d)) if d[i] == 0xFF and d[i + 1] in (0xC0, 0xC1, 0xC2, 0xC9, 0xCA))
        sos = d.index(b"\xff\xda")
        end = sos + 2
        while not (d[end] == 0xFF and d[end + 1] not in (0, *range(0xD0, 0xD8))):
            end += 1
        z = patch(d, sof + 5, b"\x00\x00")
        put(tj, f"dnl_{nm}_50x35", z[:end] + base.seg(0xDC, d[sof + 5:sof + 7]) + z[end:], "rgba8", samples=tj.decompress(d))

    # --- broken files ---------------------------------------------------------------------------------------------------
    good = tj.compress(photo(50, 35, 60), SUBSAMP=S420, **A)
    bad(tj, "arith_cut", good[:-40], refused=False)                               # (a decoder cannot see it in the data)
    dac = good.index(b"\xff\xcc")
    bad(tj, "dac_bounds", patch(good, dac + 5, b"\x03"))                          # L = 3 above U = 0
    bad(tj, "dac_table", patch(good, dac + 4, b"\x24"), refused=False)
    # noise in the first scan with coefficients 1 to 5: a run of zeros soon leaves so narrow a band
    prog = tj.compress(photo(50, 35, 61), PROGRESSIVE=1, **A)
    ac = prog.index(b"\xff\xda", prog.index(b"\xff\xda") + 2) + 10
    assert prog[ac - 3:ac - 1] == bytes([1, 5])
    end = ac
    while not (prog[end] == 0xFF and prog[end + 1] != 0):
        end += 1
    rng = np.random.default_rng(61)
    for _ in range(1000):
        d = prog[:ac] + rng.integers(0, 255, end - ac, dtype=np.uint8).tobytes() + prog[end:]
        try:
            tj.decompress(d)
        except RuntimeError as ex:
            if "bad arithmetic code" in str(ex):
                break
    else:
        raise SystemExit("no noise gives a bad arithmetic code")
    bad(tj, "arith_code", d)
    ll = tj.compress(deep(50, 35, 62, 12), 12, LOSSLESS=1, LOSSLESSPSV=1, RESTARTROWS=2)
    dri = ll.index(b"\xff\xdd")
    bad(tj, "ll_restart", patch(ll, dri + 4, struct.pack(">H", 99)))
    sos = ll.index(b"\xff\xda")
    bad(tj, "ll_predictor", patch(ll, sos + 11, b"\x08"))
    bad(tj, "ll_point_transform", patch(ll, sos + 13, b"\x0c"))
    bad(tj, "ll_cut", ll[:-60] + b"\xff\xd9")
    one = lossless_encode([deep_gray(20, 10, 63, 12)], [(1, 1)], 20, 10, 12, 1)
    sos = one.index(b"\xff\xda")
    bad(tj, "ll_two_scans", one[:-2] + one[sos:], refused=False)
    bad(tj, "ll_17bit", patch(one, one.index(b"\xff\xc3") + 4, b"\x11"))

    total = sum(os.path.getsize(os.path.join(OUT, f)) for f in os.listdir(OUT) if f.startswith("deep_"))
    print(f"\n{len(names)} fixtures, {total / 1024:.0f} KiB")


if __name__ == "__main__":
    sys.exit(main())

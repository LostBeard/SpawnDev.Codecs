#!/usr/bin/env python3
"""
Generates the AVIF fixtures: SpawnDev.Codecs.Demo.Shared/TestData/Avif/<name>.avif, the pixels of all frames one after the other as stored (<name>.rgba8.gz, and
<name>.rgba16.gz for pictures above 8 bits), for files with clap / irot / imir also the picture as it is to be shown (<name>.shown.gz, RGBA8), and files.tsv.

Truth: dav1d (through ffmpeg) decodes every AV1 picture to planes, which its own conformance makes certain; the conversion to RGBA is done here in double precision by
the equations of ITU-T H.273 with chroma interpolated linearly between sample centres, and rounded to the nearest value. Grids, alpha, layers and transformations are put
together here with numpy, not by a decoder of AVIF files.

Checks while generating: Pillow (libavif 1.3) opens every file it can read; the largest difference is printed. It converts with libyuv's 8-bit arithmetic, so up to 3
steps (at an odd right edge up to 8) are its rounding, not ours; its factors for blue end at 2, so BT.2020's blue (2.14) is far off there.
With matrix 12 and the primaries 5 it takes BT.601's weights instead of those H.273 derives from the primaries. It does not open items inside other items.

The files come from three writers: Pillow (libavif), ffmpeg's avif muxer, and the box writer here for what neither writes: grids, alpha per grid cell, items in idat or in
another item, wide fields, several extents, clean aperture, layers with an operating point or a layer selector, and each matrix of H.273 over the same AV1 picture.

Run:   py -3.13 scripts/images/make_avif_fixtures.py        (needs numpy + pillow 12, ffmpeg with libaom and libdav1d on the PATH)
"""
import gzip
import io
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "Avif")
os.makedirs(OUT, exist_ok=True)
TMP = tempfile.mkdtemp(prefix="avif_")
table = []


def run(args, data=None):
    r = subprocess.run(args, input=data, capture_output=True)
    if r.returncode != 0:
        sys.exit(f"{' '.join(args)}\n{r.stderr.decode(errors='replace')[-2000:]}")
    return r.stdout


def picture(w, h, seed=1, shift=0):
    """A picture with gradients, hard coloured edges and a little noise."""
    y, x = np.mgrid[0:h, 0:w]
    x = x + shift
    a = np.dstack([128 + 100 * np.sin(x / 9 + y / 17), 128 + 110 * np.cos(x / 13 - y / 7), 128 + 90 * np.sin((x + y) / 11)])
    a[h // 4:h // 2, w // 4:w // 2] = (230, 20, 40)
    a[h // 2:, : w // 5] = (10, 200, 250)
    return np.clip(a + np.random.default_rng(seed).normal(0, 5, a.shape), 0, 255).astype(np.uint8)


def alpha_of(w, h, shift=0):
    y, x = np.mgrid[0:h, 0:w]
    a = 255 * (0.5 + 0.7 * np.sin((x + shift) / 10) * np.cos(y / 8))
    return np.clip(a, 0, 255).astype(np.uint8)


# ----------------------------------------------------------------------------------------------------------------------------------------
# AV1 in and out
# ----------------------------------------------------------------------------------------------------------------------------------------

def leb128(d, p):
    v = k = 0
    while True:
        b = d[p]
        v |= (b & 127) << (7 * k)
        p, k = p + 1, k + 1
        if b < 128:
            return v, p


def obus(d):
    """(type, extension byte or None, payload) of each OBU."""
    p, out = 0, []
    while p < len(d):
        h = d[p]
        p += 1
        ext = None
        if h & 4:
            ext, p = d[p], p + 1
        n = len(d) - p
        if h & 2:
            n, p = leb128(d, p)
        out.append((h >> 3 & 15, ext, d[p:p + n]))
        p += n
    return out


def obu(kind, payload, ext=None):
    n, size = len(payload), b""
    while True:
        size += bytes([n & 127 | (128 if n > 127 else 0)])
        n >>= 7
        if not n:
            break
    return bytes([kind << 3 | (4 if ext is not None else 0) | 2]) + (bytes([ext]) if ext is not None else b"") + size + payload


def encode(frames, pix_fmt, *options):
    """Encode RGB arrays with libaom: the temporal units, without their delimiters. The matrix used for the conversion does not matter: the planes are the truth."""
    h, w = frames[0].shape[:2]
    data = b"".join(f.tobytes() for f in frames)
    ivf = run(["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-i", "-", "-pix_fmt", pix_fmt, "-c:v", "libaom-av1", "-crf", "20",
               "-cpu-used", "6", *options, "-f", "ivf", "-"], data)
    p, units = 32, []
    while p < len(ivf):
        n = struct.unpack("<I", ivf[p:p + 4])[0]
        units.append(b"".join(obu(k, d, e) for k, e, d in obus(ivf[p + 12:p + 12 + n]) if k != 2))
        p += 12 + n
    return units


def bits(d):
    return "".join(f"{b:08b}" for b in d)


def config(unit):
    """The av1C box's content for a temporal unit, from its sequence header."""
    seq = next(d for k, _, d in obus(unit) if k == 1)
    b, p = bits(seq), 0

    def u(n):
        nonlocal p
        p += n
        return int(b[p - n:p] or "0", 2)
    profile, _, reduced = u(3), u(1), u(1)
    if reduced:
        level, tier = u(5), 0
    else:
        assert u(1) == 0, "timing info"
        delay = u(1)
        level = tier = None
        for _ in range(u(5) + 1):
            u(12)
            lv = u(5)
            t = u(1) if lv > 7 else 0
            if delay and u(1):
                u(4)
            if level is None:
                level, tier = lv, t
    wb, hb = u(4) + 1, u(4) + 1
    u(wb + hb)
    if not reduced:
        assert u(1) == 0, "frame ids"
    u(3)   # 128x128, filter intra, intra edge
    if not reduced:
        u(4)   # inter-intra, masked, warped, dual filter
        if u(1):
            u(2)
            hint = True
        else:
            hint = False
        sct = 2 if u(1) else u(1)
        if sct > 0 and not u(1):
            u(1)
        if hint:
            u(3)
    u(3)   # superres, cdef, restoration
    high = u(1)
    twelve = u(1) if profile == 2 and high else 0
    mono = 0 if profile == 1 else u(1)
    cicp = (2, 2, 2)
    if u(1):
        cicp = u(8), u(8), u(8)
    range_at = p
    if mono:
        full, sx, sy = u(1), 1, 1
    elif cicp == (1, 13, 0):
        full, sx, sy = 1, 0, 0
    else:
        full = u(1)
        if profile == 0:
            sx = sy = 1
        elif profile == 1:
            sx = sy = 0
        elif twelve:
            sx = u(1)
            sy = u(1) if sx else 0
        else:
            sx, sy = 1, 0
    depth = 12 if twelve else 10 if high else 8
    c = bytes([0x81, profile << 5 | level, tier << 7 | high << 6 | twelve << 5 | mono << 4 | sx << 3 | sy << 2, 0])
    return c, dict(depth=depth, mono=mono, sx=sx, sy=sy, cicp=cicp, full=full, range_at=range_at)


def in_limited_range(unit):
    """The same samples, said to be in the limited range (ffmpeg makes gray pictures only in the full one)."""
    at = config(unit)[1]["range_at"]
    out = b""
    for k, e, d in obus(unit):
        if k == 1:
            d = bytearray(d)
            assert d[at >> 3] >> (7 - (at & 7)) & 1
            d[at >> 3] &= ~(1 << (7 - (at & 7)))
        out += obu(k, bytes(d), e)
    return out


def decode(units, w, h, info):
    """dav1d's planes of every shown picture: arrays Y, U, V (U and V None when monochrome)."""
    data = b"".join(obu(2, b"") + u for u in units)
    raw = np.frombuffer(run(["ffmpeg", "-v", "error", "-f", "obu", "-c:v", "libdav1d", "-i", "-", "-fps_mode", "passthrough", "-f", "rawvideo", "-"], data),
                        "<u2" if info["depth"] > 8 else np.uint8)
    cw, ch = (w + info["sx"]) >> info["sx"], (h + info["sy"]) >> info["sy"]
    size = w * h + (0 if info["mono"] else 2 * cw * ch)
    assert len(raw) % size == 0 and len(raw) >= size, (len(raw), size)
    out = []
    for k in range(0, len(raw), size):
        f = raw[k:k + size].astype(np.int64)
        y = f[:w * h].reshape(h, w)
        # (ffmpeg gives identity 4:4:4 as gbrp, whose planes are written in the same order G, B, R as AV1 has them)
        out.append((y, None, None) if info["mono"] else (y, f[w * h:w * h + cw * ch].reshape(ch, cw), f[w * h + cw * ch:].reshape(ch, cw)))
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------
# Colour
# ----------------------------------------------------------------------------------------------------------------------------------------

CHROMATICITIES = {1: ((.64, .33), (.30, .60), (.15, .06), (.3127, .3290)), 9: ((.708, .292), (.170, .797), (.131, .046), (.3127, .3290)),
                  12: ((.680, .320), (.265, .690), (.150, .060), (.3127, .3290)), 5: ((.64, .33), (.29, .60), (.15, .06), (.3127, .3290))}


def weights(matrix, primaries):
    fixed = {1: (.2126, .0722), 4: (.30, .11), 2: (.299, .114), 5: (.299, .114), 6: (.299, .114), 7: (.212, .087), 9: (.2627, .0593)}
    if matrix in fixed:
        return fixed[matrix]
    assert matrix == 12
    c = CHROMATICITIES[primaries]
    xyz = np.array([[x / y, 1, (1 - x - y) / y] for x, y in c]).T   # columns: R, G, B, white with Y = 1
    amount = np.linalg.solve(xyz[:, :3], xyz[:, 3])
    return amount[0], amount[2]


def interpolate(c, n, subsampled, axis):
    if not subsampled:
        return c.astype(np.float64)
    at = (np.arange(n) - 0.5) / 2   # the place of a pixel's centre between the chroma samples' centres
    low = np.floor(at).astype(int)
    t = at - low
    a, b = np.take(c, np.clip(low, 0, c.shape[axis] - 1), axis), np.take(c, np.clip(low + 1, 0, c.shape[axis] - 1), axis)
    t = t.reshape((-1, 1) if axis == 0 else (1, -1))
    return a * (1 - t) + b * t


def to_rgb(planes, info, matrix, primaries, full):
    """The colours as real numbers, 0 to 1 (not clamped)."""
    y, u, v = planes
    h, w = y.shape
    d = info["depth"]
    unit = 1 << (d - 8)
    black, luma, chroma = (0, (1 << d) - 1, (1 << d) - 1) if full else (16 * unit, 219 * unit, 224 * unit)
    if u is None:
        g = (y - black) / luma
        return np.dstack([g, g, g])
    u, v = (interpolate(interpolate(c, w, info["sx"], 1), h, info["sy"], 0) for c in (u, v))
    middle = 1 << (d - 1)
    if matrix == 0:
        return np.dstack([(v - black) / luma, (y - black) / luma, (u - black) / luma])
    if matrix == 8:   # Y, Cg, Co of the integers R, G, B
        t = y - (u - middle)
        return (np.dstack([t + (v - middle), y + (u - middle), t - (v - middle)]) - black) / luma
    if matrix in (16, 17):
        cg, co = u.astype(np.int64) - middle, v.astype(np.int64) - middle
        t = y - (cg >> 1)
        b = t - (co >> 1)
        return np.dstack([b + co, t + cg, b]) / ((1 << (d - (2 if matrix == 16 else 1))) - 1)
    kr, kb = weights(matrix, primaries)
    y, u, v = (y - black) / luma, (u - middle) / chroma, (v - middle) / chroma
    r, b = y + 2 * (1 - kr) * v, y + 2 * (1 - kb) * u
    return np.dstack([r, (y - kr * r - kb * b) / (1 - kr - kb), b])


def nearest(x, top):
    return np.floor(np.clip(x, 0, 1) * top + 0.5).astype(np.int64)


def rgba(colour, info, matrix, primaries, full, alpha, alpha_info, premultiplied, top):
    rgb = np.clip(to_rgb(colour, info, matrix, primaries, full), 0, 1)
    if alpha is None:
        a = np.full(rgb.shape[:2], top, np.int64)
    else:
        d = alpha_info["depth"]
        black, luma = (0, (1 << d) - 1) if alpha_info["full"] else (16 << (d - 8), 219 << (d - 8))
        a = nearest((alpha[0] - black) / luma, top)
        if premultiplied:
            rgb = np.where(a[..., None] > 0, np.minimum(rgb * top, a[..., None]) / np.maximum(a[..., None], 1), 0)
    return np.dstack([nearest(rgb, top), a])


# ----------------------------------------------------------------------------------------------------------------------------------------
# The box writer
# ----------------------------------------------------------------------------------------------------------------------------------------

def box(kind, *content):
    body = b"".join(content)
    return struct.pack(">I", 8 + len(body)) + kind.encode() + body


def fullbox(kind, version, flags, *content):
    return box(kind, bytes([version]) + flags.to_bytes(3, "big"), *content)


def ispe(w, h):
    return fullbox("ispe", 0, 0, struct.pack(">II", w, h))


def nclx(primaries, transfer, matrix, full):
    return box("colr", b"nclx", struct.pack(">HHHB", primaries, transfer, matrix, 128 if full else 0))


ALPHA = fullbox("auxC", 0, 0, b"urn:mpeg:mpegB:cicp:systems:auxiliary:alpha\0")


class Item:
    """number, type, data, properties [(box, essential)], references [(kind, [numbers])], where: file, idat or an item's number."""
    def __init__(self, number, kind, data, properties=(), references=(), where="file", parts=1, mime=None):
        self.number, self.kind, self.data, self.properties, self.references = number, kind, data, list(properties), list(references)
        self.where, self.parts, self.mime = where, parts, mime


def write(items, primary, wide=False, brand=b"avif", compatible=(b"avif", b"mif1", b"miaf"), meta_last=False):
    """An AVIF file. wide: 32-bit numbers of items, 64-bit offsets and 16-bit property indexes."""
    ftyp = box("ftyp", brand, struct.pack(">I", 0), *compatible)
    boxes, links = [], []
    for it in items:
        mine = []
        for data, essential in it.properties:
            if data not in boxes:
                boxes.append(data)
            mine.append((boxes.index(data) + 1, essential))
        if mine:
            links.append((it.number, mine))
    number = (lambda n: struct.pack(">I", n)) if wide else (lambda n: struct.pack(">H", n))
    ipma = b"".join(number(n) + bytes([len(m)]) + b"".join(struct.pack(">H", i | (0x8000 if e else 0)) if wide else bytes([i | (128 if e else 0)]) for i, e in m) for n, m in links)
    iprp = box("iprp", box("ipco", *boxes), fullbox("ipma", 1 if wide else 0, 1 if wide else 0, struct.pack(">I", len(links)), ipma))
    infe = b"".join(fullbox("infe", 3 if wide else 2, 0, number(it.number), struct.pack(">H", 0), it.kind.encode(), b"\0",
                            (it.mime.encode() + b"\0") if it.mime else b"") for it in items)
    iinf = fullbox("iinf", 1 if wide else 0, 0, struct.pack(">I" if wide else ">H", len(items)), infe)
    refs = b"".join(box(kind, number(it.number), struct.pack(">H", len(to)), *[number(n) for n in to]) for it in items for kind, to in it.references)
    iref = fullbox("iref", 1 if wide else 0, 0, refs) if refs else b""
    pitm = fullbox("pitm", 1 if wide else 0, 0, number(primary))
    hdlr = fullbox("hdlr", 0, 0, struct.pack(">I", 0), b"pict", bytes(12), b"\0")
    idat_data, at_idat = b"", {}
    for it in items:
        if it.where == "idat":
            at_idat[it.number] = len(idat_data)
            idat_data += it.data
    idat = box("idat", idat_data) if idat_data else b""
    methods = wide or any(it.where != "file" for it in items)

    def meta(file_at):
        out = b""
        for it in items:
            method = 0 if it.where == "file" else 1 if it.where == "idat" else 2
            base = file_at[it.number] if method == 0 else at_idat[it.number] if method == 1 else 0
            n = len(it.data)
            cuts = [n * k // it.parts for k in range(it.parts + 1)]
            if method == 2:
                cuts = [it.inner, it.inner + n]
            out += number(it.number) + (struct.pack(">H", method) if methods else b"") + struct.pack(">H", 0)
            out += (struct.pack(">Q", base) if wide else b"") + struct.pack(">H", len(cuts) - 1)
            for a, b in zip(cuts, cuts[1:]):
                # wide: base offset and extents of 64 bits, with an extent index of 32
                out += struct.pack(">IQQ", 1, a, b - a) if wide else struct.pack(">II", base + a, b - a)
        version = 2 if wide else 1 if methods else 0
        iloc = fullbox("iloc", version, 0, bytes([0x88, 0x84] if wide else [0x44, 0x00]), struct.pack(">I" if wide else ">H", len(items)), out)
        return fullbox("meta", 0, 0, hdlr, pitm, iloc, iinf, iref, iprp, idat)
    zero = {it.number: 0 for it in items}
    start = len(ftyp) + (0 if meta_last else len(meta(zero))) + 8
    at, body = {}, b""
    for it in items:
        if it.where == "file":
            at[it.number] = start + len(body)
            body += it.data
    mdat = box("mdat", body)
    return ftyp + (mdat + meta(at) if meta_last else meta(at) + mdat)


# ----------------------------------------------------------------------------------------------------------------------------------------
# Reading what Pillow and ffmpeg wrote (only as much as those two need)
# ----------------------------------------------------------------------------------------------------------------------------------------

def children(d, start, end):
    p = start
    while p < end:
        n, kind = struct.unpack(">I4s", d[p:p + 8])
        head = 8
        if n == 1:
            n, head = struct.unpack(">Q", d[p + 8:p + 16])[0], 16
        yield kind.decode("latin1"), p + head, p + n
        p += n


def find(d, start, end, *path):
    for kind, a, b in children(d, start, end):
        if kind == path[0]:
            yield from [(a, b)] if len(path) == 1 else find(d, a + (4 if kind == "meta" else 0), b, *path[1:])


def samples(d):
    """The samples of each track of a sequence."""
    out = []
    for a, b in find(d, 0, len(d), "moov", "trak", "mdia", "minf", "stbl"):
        size, = find(d, a, b, "stsz")
        fixed, n = struct.unpack(">II", d[size[0] + 4:size[0] + 12])
        sizes = [fixed] * n if fixed else struct.unpack(f">{n}I", d[size[0] + 12:size[0] + 12 + 4 * n])
        table = list(find(d, a, b, "stco")) or None
        offsets = struct.unpack(">%dI" % struct.unpack(">I", d[table[0][0] + 4:table[0][0] + 8]), d[table[0][0] + 8:table[0][1]])
        c, = find(d, a, b, "stsc")
        runs = struct.iter_unpack(">III", d[c[0] + 8:c[1]])
        runs = list(runs)
        k, mine = 0, []
        for i, at in enumerate(offsets):
            each = next(r[1] for r in reversed(runs) if r[0] <= i + 1)
            for _ in range(each):
                if k < n:
                    mine.append(d[at:at + sizes[k]])
                    at += sizes[k]
                    k += 1
        out.append(mine)
    return out


def items_of(d):
    """The av01 items' data in the order of their numbers (Pillow: 1 = colour, 2 = alpha)."""
    (m, end), = find(d, 0, len(d), "meta")
    a, b = next(find(d, m + 4, end, "iloc"))
    version, (one, two) = d[a], d[a + 4:a + 6]
    assert version == 0 and one == 0x44 and two == 0, (version, one, two)
    p, out = a + 8, {}
    for _ in range(struct.unpack(">H", d[a + 6:a + 8])[0]):
        number, _, extents = struct.unpack(">HHH", d[p:p + 6])
        p += 6
        data = b""
        for _ in range(extents):
            at, n = struct.unpack(">II", d[p:p + 8])
            data += d[at:at + n]
            p += 8
        out[number] = data
    return out


# ----------------------------------------------------------------------------------------------------------------------------------------
# Files
# ----------------------------------------------------------------------------------------------------------------------------------------

def gz(name, a):
    with open(os.path.join(OUT, name), "wb") as f:
        f.write(gzip.compress(a.tobytes(), 9, mtime=0))


def turn(a, orientation):
    """The picture as it is shown, by the meaning of the EXIF orientation."""
    return {1: lambda x: x, 2: lambda x: x[:, ::-1], 3: lambda x: x[::-1, ::-1], 4: lambda x: x[::-1], 5: lambda x: x.swapaxes(0, 1), 6: lambda x: np.rot90(x, -1),
            7: lambda x: x.swapaxes(0, 1)[::-1, ::-1], 8: lambda x: np.rot90(x)}[orientation](a)


def save(name, data, frames, w, h, info, *, matrix, primaries=2, transfer=2, full, alphas=None, alpha_info=None, premultiplied=False, ms=None, plays=-1, orientation=1, clap=None,
         note="", grid=(1, 1), pillow=True):
    """frames, alphas: planes of each frame."""
    with open(os.path.join(OUT, name + ".avif"), "wb") as f:
        f.write(data)
    make = lambda top: np.stack([rgba(c, info, matrix, primaries, full, a, alpha_info, premultiplied, top) for c, a in zip(frames, alphas or [None] * len(frames))])
    eight = make(255).astype(np.uint8)
    gz(name + ".rgba8.gz", eight)
    if info["depth"] > 8:
        gz(name + ".rgba16.gz", make(65535).astype("<u2"))
    shown = eight[0]
    if orientation != 1 or clap:
        x, y, cw, ch = clap or (0, 0, w, h)
        shown = turn(eight[0][y:y + ch, x:x + cw], orientation)
        gz(name + ".shown.gz", np.ascontiguousarray(shown))
    ms = ms or [0]
    table.append("\t".join(map(str, [name, w, h, len(frames), info["depth"], int(alphas is not None), orientation, plays, ",".join(map(str, ms)), int(premultiplied),
                                     ["", "4:0:0"][info["mono"]] or {(1, 1): "4:2:0", (1, 0): "4:2:2", (0, 0): "4:4:4"}[info["sx"], info["sy"]],
                                     "%dx%d" % grid, ",".join(map(str, clap)) if clap else "-", "%dx%d" % (shown.shape[1], shown.shape[0])])))
    said = ""
    if pillow:
        try:
            with Image.open(io.BytesIO(data)) as im:
                worst = []
                for k in range(getattr(im, "n_frames", 1)):
                    im.seek(k)
                    got = np.asarray(im.convert("RGBA")).astype(int)
                    want = eight[k].astype(int)
                    if got.shape != want.shape:   # libavif's callers apply irot and imir themselves; Pillow leaves it to EXIF
                        want = shown.astype(int)
                    seen = want[..., 3] > 16
                    worst.append("/".join(map(str, np.abs(got - want)[seen].max(0))) if got.shape == want.shape else f"{got.shape}")
                said = f"libavif differs by at most {worst}"
                if (o := im.getexif().get(0x112, 1)) != 1 or orientation != 1:
                    said += f", says orientation {o}"
        except Exception as e:
            said = f"libavif: {type(e).__name__} {e}"
    print(f"{name:28s} {len(data):6d} B  {w}x{h} x{len(frames)}  {info['depth']} bit {note} {said}")


def pillow_file(name, w, h, note="", mode="RGB", frames=1, plays=-1, orientation=1, **options):
    pictures = []
    for k in range(frames):
        rgb = picture(w, h, 1 + k, 3 * k)
        if mode == "RGBA":
            pictures.append(Image.fromarray(np.dstack([rgb, alpha_of(w, h, 3 * k)]), "RGBA"))
        else:
            pictures.append(Image.fromarray(rgb))
    f = io.BytesIO()
    if frames > 1:
        options |= dict(save_all=True, append_images=pictures[1:])
    pictures[0].save(f, "AVIF", **({"speed": 8, "quality": 80} | options))
    d = f.getvalue()
    tracks = samples(d) if frames > 1 else [[x] for _, x in sorted(items_of(d).items())]
    tracks = [t for t in tracks if obus(t[0])[0][0] in (1, 2)]
    _, info = config(tracks[0][0])
    alphas = alpha_info = None
    if mode == "RGBA":
        _, alpha_info = config(tracks[1][0])
        alphas = decode(tracks[1], w, h, alpha_info)
    ms = options.get("duration", [0] * frames)
    save(name, d, decode(tracks[0], w, h, info), w, h, info, matrix=info["cicp"][2], primaries=info["cicp"][0], full=info["full"], alphas=alphas, alpha_info=alpha_info,
         premultiplied=options.get("alpha_premultiplied", False), ms=ms, plays=plays, orientation=orientation, note=note)


def main():
    # --- libavif's files
    for ss in ("4:2:0", "4:2:2", "4:4:4", "4:0:0"):
        for size, rng in (((64, 48), "full"), ((33, 21), "limited")):
            pillow_file(f"libavif_{ss.replace(':', '')}_{rng}", *size, subsampling=ss, range=rng)
    pillow_file("libavif_alpha", 61, 47, mode="RGBA", quality=70)
    pillow_file("libavif_premultiplied", 64, 48, mode="RGBA", alpha_premultiplied=True, subsampling="4:4:4", quality=90)
    exif = Image.Exif()
    exif[0x010E] = "a picture with metadata"
    from PIL import ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    xmp = b'<?xpacket begin=""?><x:xmpmeta xmlns:x="adobe:ns:meta/"/><?xpacket end="w"?>'
    pillow_file("libavif_metadata", 32, 24, icc_profile=icc, exif=exif.tobytes(), xmp=xmp)
    # Pillow gives the EXIF block without its "Exif\\0\\0", as the file has it
    for n, d in (("icc", icc), ("exif", exif.tobytes().removeprefix(b"Exif\0\0")), ("xmp", xmp)):
        with open(os.path.join(OUT, f"libavif_metadata.{n}"), "wb") as f:
            f.write(d)
    for o in range(2, 9):
        exif = Image.Exif()
        exif[0x112] = o
        pillow_file(f"libavif_orientation{o}", 24, 16, orientation=o, exif=exif.tobytes(), quality=60)
    pillow_file("libavif_sequence", 48, 32, frames=5, plays=0, duration=[100, 40, 250, 1000, 70])
    pillow_file("libavif_sequence_alpha", 47, 33, frames=4, plays=0, mode="RGBA", duration=[50, 60, 70, 80])

    # --- AV1 pictures of libaom in files written here
    one = [picture(64, 48, 5)]
    still = ("-still-picture", "1", "-frames:v", "1")
    for fmt in ("yuv420p10le", "yuv422p10le", "yuv444p10le", "yuv420p12le", "yuv422p12le", "yuv444p12le", "gray10le", "gray12le", "yuv422p"):
        full = fmt in ("yuv444p10le", "yuv420p12le", "gray12le")
        unit, = encode(one, fmt, *still, "-color_range", "pc" if full else "tv", "-colorspace", "bt2020nc", "-color_primaries", "bt2020", "-color_trc", "smpte2084")
        if fmt == "gray10le":
            unit = in_limited_range(unit)
        c, info = config(unit)
        assert info["full"] == full, (fmt, info)
        # no colr box: the stream's own description counts
        d = write([Item(1, "av01", unit, [(ispe(64, 48), False), (box("av1C", c), True)])], 1)
        save(f"aom_{fmt.removesuffix('le')}", d, decode([unit], 64, 48, info), 64, 48, info, matrix=info["cicp"][2], primaries=info["cicp"][0], full=full)

    # each matrix over one picture: colr counts before the stream
    unit8, = encode(one, "yuv444p", *still)
    unit10, = encode(one, "yuv444p10le", *still)
    for matrix, primaries, full, unit in ((1, 1, False, unit8), (2, 2, True, unit8), (4, 4, True, unit8), (6, 6, False, unit8), (7, 7, False, unit8), (9, 9, True, unit10), (12, 12, False, unit8),
                                          (12, 5, True, unit10), (8, 1, True, unit8), (8, 1, False, unit10), (0, 1, True, unit8), (0, 1, False, unit10), (16, 1, True, unit10), (17, 1, True, unit10)):
        c, info = config(unit)
        d = write([Item(1, "av01", unit, [(ispe(64, 48), False), (box("av1C", c), True), (nclx(primaries, 13, matrix, full), False)])], 1)
        save(f"matrix{matrix}_{primaries}_{'full' if full else 'limited'}_{info['depth']}", d, decode([unit], 64, 48, info), 64, 48, info, matrix=matrix, primaries=primaries, full=full)

    # alpha of 10 bits in the limited range beside colours of 8 bits, multiplied; and without
    grey = np.repeat(alpha_of(64, 48)[..., None], 3, 2)
    auxiliary = in_limited_range(encode([grey], "gray10le", *still)[0])
    ca, alpha_info = config(auxiliary)
    for unit, premultiplied, name in ((unit10, False, "alpha10_limited"), (unit10, True, "alpha10_limited_premultiplied"), (unit8, False, "alpha10_with_8")):   # (the last: MIAF wants one depth)
        c, info = config(unit)
        d = write([Item(1, "av01", unit, [(ispe(64, 48), False), (box("av1C", c), True), (nclx(1, 13, 6, True), False)], [("prem", [2])] if premultiplied else []),
                   Item(2, "av01", auxiliary, [(ispe(64, 48), False), (box("av1C", ca), True), (ALPHA, True)], [("auxl", [1])])], 1)
        save(name, d, decode([unit], 64, 48, info), 64, 48, info, matrix=6, primaries=1, full=True,
             alphas=decode([auxiliary], 64, 48, alpha_info), alpha_info=alpha_info, premultiplied=premultiplied)

    # --- places and field widths
    unit, = encode([picture(32, 24, 7)], "yuv420p", *still)
    c, info = config(unit)
    planes = decode([unit], 32, 24, info)
    properties = [(ispe(32, 24), False), (box("av1C", c), True), (nclx(1, 13, 6, False), False)]
    say = dict(matrix=6, primaries=1, full=False)
    save("place_idat", write([Item(1, "av01", unit, properties, where="idat")], 1), planes, 32, 24, info, **say)
    inner = Item(2, "av01", unit, properties, [("iloc", [1])], where=1)
    inner.inner = 5
    save("place_item", write([Item(1, "blob", b"12345" + unit + b"678"), inner], 2), planes, 32, 24, info, **say)
    save("place_wide", write([Item(70000, "av01", unit, properties, parts=3)], 70000, wide=True), planes, 32, 24, info, **say)
    save("place_parts_meta_last", write([Item(9, "av01", unit, properties, parts=4)], 9, meta_last=True), planes, 32, 24, info, **say)
    save("brand_mif1", write([Item(1, "av01", unit, properties)], 1, brand=b"mif1", compatible=(b"mif1", b"miaf", b"MA1B", b"avif")), planes, 32, 24, info, **say)

    # --- grids
    def grid(name, fmt, columns, rows, cell, w, h, alpha=None, wide_size=False):
        big = picture(columns * cell, rows * cell, 11)
        cut = [(r, k) for r in range(rows) for k in range(columns)]
        part = lambda a, r, k: a[r * cell:(r + 1) * cell, k * cell:(k + 1) * cell]
        units = [encode([part(big, r, k)], fmt, *still)[0] for r, k in cut]
        c, info = config(units[0])
        cells = [decode([u], cell, cell, info)[0] for u in units]
        join = lambda k, sx, sy: np.block([[cells[r * columns + i][k] for i in range(columns)] for r in range(rows)])[:(h + sy) >> sy, :(w + sx) >> sx]
        planes = (join(0, 0, 0), None, None) if info["mono"] else (join(0, 0, 0), join(1, info["sx"], info["sy"]), join(2, info["sx"], info["sy"]))
        shape = bytes([0, 1 if wide_size else 0, rows - 1, columns - 1]) + struct.pack(">II" if wide_size else ">HH", w, h)
        cell_properties = [(ispe(cell, cell), False), (box("av1C", c), True)]
        n = len(units)
        items = [Item(1, "grid", shape, [(ispe(w, h), False), (nclx(1, 13, 1, True), False)], [("dimg", list(range(2, 2 + n)))], where="idat")]
        items += [Item(2 + k, "av01", u, cell_properties) for k, u in enumerate(units)]
        alphas = alpha_info = None
        if alpha:
            opacity = np.repeat(alpha_of(columns * cell, rows * cell)[..., None], 3, 2)
            units = [encode([part(opacity, r, k)], "gray", *still, "-color_range", "pc")[0] for r, k in cut]
            ca, alpha_info = config(units[0])
            cells = [decode([u], cell, cell, alpha_info)[0] for u in units]
            alphas = [(join(0, 0, 0), None, None)]
            its = [(ispe(cell, cell), False), (box("av1C", ca), True)]
            if alpha == "grid":
                items.append(Item(50, "grid", shape, [(ispe(w, h), False), (ALPHA, True)], [("auxl", [1]), ("dimg", list(range(51, 51 + n)))], where="idat"))
                items += [Item(51 + k, "av01", u, its) for k, u in enumerate(units)]
            else:
                items += [Item(51 + k, "av01", u, its + [(ALPHA, True)], [("auxl", [2 + k])]) for k, u in enumerate(units)]
        save(name, write(items, 1), [planes], w, h, info, matrix=1, primaries=1, full=True, alphas=alphas, alpha_info=alpha_info, grid=(columns, rows))
    grid("grid_420", "yuv420p", 3, 2, 64, 170, 100)
    grid("grid_444_10_wide", "yuv444p10le", 2, 1, 64, 128, 64, wide_size=True)
    grid("grid_422", "yuv422p", 1, 2, 64, 62, 127)
    grid("grid_400", "gray", 2, 2, 64, 99, 89)
    grid("grid_420_odd", "yuv420p", 2, 2, 64, 101, 67)   # (MIAF wants even sizes, but what is meant is clear)
    grid("grid_alpha_grid", "yuv420p", 2, 2, 64, 126, 98, alpha="grid")
    grid("grid_alpha_cells", "yuv420p", 2, 1, 64, 120, 64, alpha="cells")

    # --- clean aperture, rotation, mirroring
    unit, = encode([picture(40, 28, 9)], "yuv420p", *still)
    c, info = config(unit)
    planes = decode([unit], 40, 28, info)
    base = [(ispe(40, 28), False), (box("av1C", c), True), (nclx(1, 13, 6, False), False)]
    # 30 x 20 with its left upper corner at (3, 7): the centre is 18 - 20 = -2 and 17 - 14 = 3 from the picture's
    aperture = box("clap", struct.pack(">IIIIiIiI", 30, 1, 20, 1, -2, 1, 3, 1))
    half = box("clap", struct.pack(">IIIIiIiI", 31, 1, 26, 2, -3, 2, 1, 2))   # 31 x 13, corner (3, 8): -1.5 and +0.5
    save("clap", write([Item(1, "av01", unit, base + [(aperture, True)])], 1), planes, 40, 28, info, clap=(3, 7, 30, 20), **say)
    save("clap_irot_imir", write([Item(1, "av01", unit, base + [(half, True), (box("irot", b"\1"), True), (box("imir", b"\1"), True)])], 1), planes, 40, 28, info,
         clap=(3, 8, 31, 13), orientation=7, **say)
    for angle, axis, orientation in ((1, None, 8), (2, None, 3), (3, None, 6), (0, 0, 4), (0, 1, 2), (1, 0, 5), (2, 0, 2), (3, 0, 7), (2, 1, 4), (3, 1, 5)):
        p = base + ([(box("irot", bytes([angle])), True)] if angle else []) + ([(box("imir", bytes([axis])), True)] if axis is not None else [])
        # the meaning by the two boxes' own definitions: quarter turns against the clock, then top and bottom (0) or left and right (1) change places
        a = np.rot90(np.arange(6).reshape(2, 3), angle)
        a = a if axis is None else a[::-1] if axis == 0 else a[:, ::-1]
        assert np.array_equal(a, turn(np.arange(6).reshape(2, 3), orientation)), (angle, axis, orientation)
        save(f"irot{angle}" + (f"_imir{axis}" if axis is not None else ""), write([Item(1, "av01", unit, p)], 1), planes, 40, 28, info, orientation=orientation, **say)

    # --- layers: two key frames of one stream become the spatial layers 0 and 1, with the operating points 0 (both) and 1 (only the first)
    units = encode([picture(48, 32, 21), picture(48, 32, 22, 30)], "yuv420p", "-lag-in-frames", "0", "-force_key_frames", "expr:1")
    c, info = config(units[0])
    first, second = decode(units[:1], 48, 32, info), decode(units[1:], 48, 32, info)
    b = bits(next(d for k, _, d in obus(units[0]) if k == 1))
    assert b[4:12] == "0" * 8 and int(b[12:24], 2) == 0, "not a plain sequence header: " + b[:32]
    level = b[24:29] + (b[29] if int(b[24:29], 2) > 7 else "")
    rest = b[24 + len(level):].rstrip("0")[:-1]
    b = b[:7] + "00001" + f"{0x301:012b}" + level + f"{0x101:012b}" + level + rest + "1"
    b += "0" * (-len(b) % 8)
    header = obu(1, int(b, 2).to_bytes(len(b) // 8, "big"))
    layered = header + b"".join(obu(k, d, s << 3) for s, u in enumerate(units) for k, _, d in obus(u) if k in (3, 4, 6))
    base = [(ispe(48, 32), False), (box("av1C", c), True), (nclx(1, 13, 6, False), False)]
    for name, more, truth in (("layers", [], second), ("layers_a1op1", [(box("a1op", b"\1"), True)], first), ("layers_lsel0", [(box("lsel", b"\0\0"), True)], first),
                              ("layers_lsel1", [(box("lsel", b"\0\1"), True)], second)):
        save(name, write([Item(1, "av01", layered, base + more)], 1), truth, 48, 32, info, **say)

    # --- ffmpeg's avif muxer: a sequence of 10 bits that plays three times, and one whose frames depend on each other
    moving = [picture(48, 40, 31, 2 * k) for k in range(6)]
    for name, fmt, loop, plays, options in (("ffmpeg_sequence_10", "yuv420p10le", 3, 3, ("-g", "3")), ("ffmpeg_sequence_once", "yuv444p", 1, 1, ()), ("ffmpeg_sequence_forever", "yuv420p", 0, 0, ("-g", "2"))):
        path = os.path.join(TMP, "s.avif")
        run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "48x40", "-r", "20", "-i", "-", "-pix_fmt", fmt, "-c:v", "libaom-av1", "-crf", "25", "-cpu-used", "6",
             "-color_range", "tv", "-colorspace", "bt709", *options, "-loop", str(loop), path], b"".join(f.tobytes() for f in moving))
        d = open(path, "rb").read()
        track = samples(d)[0]
        _, info = config(track[0])
        save(name, d, decode(track, 48, 40, info), 48, 40, info, matrix=1, primaries=2, full=False, ms=[50] * 6, plays=plays)

    with open(os.path.join(OUT, "files.tsv"), "w", newline="\n") as f:
        f.write("\n".join(table) + "\n")
    print(len(table), "files,", sum(os.path.getsize(os.path.join(OUT, n)) for n in os.listdir(OUT)), "bytes")


main()

"""ALPH payloads written by libwebp 1.6.0 for EVERY WebPConfig alpha option (Plans/PLAN-Image-Codecs.md, "ALPH byte parity
with libwebp"): alpha_quality < 100 (QuantizeLevels level reduction, the ALPHA_PREPROCESSED_LEVELS header bit),
alpha_filtering 0 / 1 / 2 (none / fast / best), alpha_compression 0 (raw) / 1 (lossless), effort level = method 0..6.
The companion of make_webp_alph_libwebp_fixtures.py (whose 105 alpha_quality 100 / fast / lossless payloads stay as they
are, in TestData/WebPAlphLibwebp).

Each payload comes from a lossy encode by cwebp 1.6.0 built without WIC (see make_webp_lossless_libwebp_fixtures.py for
the build; the Makefile.vc cwebp reads inputs through WIC, which cannot read PAM) of a PAM (P7 RGB_ALPHA, constant grey RGB,
the plane as alpha): cwebp -q 75 -m M -alpha_q Q -alpha_filter none|fast|best -alpha_method C. cwebp imports the PAM to
YUVA (use_argb = 0) and the A plane is copied untouched into EncodeAlpha. The ALPH chunk's payload is taken from the file.
Every variant with alpha_filter fast and alpha_method 1 is also encoded by Pillow's libwebp 1.6.0 (alpha_quality, method)
and the script asserts the payloads are identical.

Writes into SpawnDev.Codecs.Demo.Shared/TestData/WebPAlphOptionsLibwebp/:
  <plane>.alpha8.gz                 the plane (width x height bytes)
  <plane>_m<M>_q<Q>_f<F>_c<C>.alph  libwebp's ALPH payload (F: 0 none, 1 fast, 2 best; C: alpha_method)
  manifest.tsv                      plane, width, height, method, alpha_q, alpha_filter, alpha_method, payload length,
                                    header byte
"""
import argparse
import gzip
import io
import os
import struct
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, features

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import make_webp_alph_libwebp_fixtures as base  # noqa: E402

REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPAlphOptionsLibwebp")
APPLE = os.path.join(REPO, "SpawnDev.Codecs.Demo.Shared", "TestData", "PngPhoto", "sdturbo_apple_512_rgb.png")
CWEBP = os.path.normpath(os.path.join(REPO, "..", "_ext", "libwebp_1_6_0_build", "cwebp-nowic", "cwebp.exe"))
FILTER_NAMES = ["none", "fast", "best"]


def planes():
    out = [(n, p) for n, p in base.synthetic_planes() if not (p == 255).all()]  # an opaque plane has no ALPH
    ph = np.asarray(Image.open(APPLE).convert("L"), np.uint8)
    out.append(("photoluma_72x56", np.ascontiguousarray(ph[150:206, 200:272])))  # many levels: QuantizeLevels at work
    soft = ph[300:340, 260:324].astype(np.float64)
    out.append(("photosoft_64x40", np.ascontiguousarray(np.clip((soft - 60) * 1.6, 0, 255).astype(np.uint8))))
    return out


def variants(w, h):
    v = []  # (method, alpha_q, alpha_filter, alpha_method)
    for m in range(7):
        for f in (0, 2):
            v.append((m, 100, f, 1))
    for m in (0, 3, 4, 6):
        for q in (0, 30, 70, 85, 99):
            v.append((m, q, 1, 1))
    for m in (2, 5):
        for q in (5, 50, 71):
            for f in (0, 2):
                v.append((m, q, f, 1))
    v.append((6, 40, 2, 1))
    if w * h <= 4096:  # raw payloads are the plane itself: small planes only
        for m in (0, 4, 6):
            for q in (100, 50):
                v.append((m, q, 1, 0))
        v.append((4, 100, 2, 0))
        v.append((4, 20, 0, 0))
    return v


def alph_of(data):
    assert data[:4] == b"RIFF" and data[8:12] == b"WEBP"
    i = 12
    while i + 8 <= len(data):
        tag, size = data[i:i + 4], struct.unpack("<I", data[i + 4:i + 8])[0]
        if tag == b"ALPH":
            return data[i + 8:i + 8 + size]
        i += 8 + size + (size & 1)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwebp", default=CWEBP)
    args = ap.parse_args()
    assert features.version("webp") == "1.6.0", f"Pillow's libwebp is {features.version('webp')}, need 1.6.0"
    ver = subprocess.run([args.cwebp, "-version"], capture_output=True, text=True, check=True).stdout.split()[0]
    assert ver == "1.6.0", ver
    os.makedirs(OUT, exist_ok=True)
    rows = []
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, plane in planes():
            h, w = plane.shape
            with gzip.GzipFile(os.path.join(OUT, name + ".alpha8.gz"), "wb", mtime=0) as g:
                g.write(plane.tobytes())
            rgba = np.zeros((h, w, 4), np.uint8)
            rgba[..., :3] = 128
            rgba[..., 3] = plane
            pam = os.path.join(tmp, name + ".pam")
            with open(pam, "wb") as f:
                f.write(b"P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n" % (w, h) + rgba.tobytes())
            for (m, q, f, c) in variants(w, h):
                out = os.path.join(tmp, "o.webp")
                subprocess.run([args.cwebp, "-quiet", "-q", "75", "-m", str(m), "-alpha_q", str(q), "-alpha_filter",
                                FILTER_NAMES[f], "-alpha_method", str(c), pam, "-o", out], check=True)
                p = alph_of(open(out, "rb").read())
                assert p is not None, (name, m, q, f, c)
                if f == 1 and c == 1:
                    bio = io.BytesIO()
                    Image.fromarray(rgba, "RGBA").save(bio, "WEBP", lossless=False, quality=75, method=m, alpha_quality=q)
                    assert alph_of(bio.getvalue()) == p, f"{name} m{m} q{q}: Pillow's libwebp 1.6.0 and cwebp disagree"
                    checked += 1
                fname = f"{name}_m{m}_q{q}_f{f}_c{c}"
                open(os.path.join(OUT, fname + ".alph"), "wb").write(p)
                rows.append(f"{name}\t{w}\t{h}\t{m}\t{q}\t{f}\t{c}\t{len(p)}\t{p[0]}")
    with open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n") as fo:
        fo.write("\n".join(rows) + "\n")
    print(f"{len(rows)} payloads into {OUT}; {checked} cross-checked with Pillow")


if __name__ == "__main__":
    sys.exit(main())

"""Lossless WebP stills written by libwebp 1.6.0's own encoder (cwebp -lossless), for the byte-parity CPU reference port
(SpawnDev.Codecs.References/Images/WebP/Lossless/WebPLosslessEncoderReference.cs, `DemoConsole lossless-ref-check`).

The oracle is cwebp 1.6.0 built WITHOUT WIC (the Windows build from Makefile.vc defines HAVE_WINCODEC_H, so its cwebp
decodes every input through WIC, which cannot read PAM and colour-manages PNG). The no-WIC cwebp is cwebp.c compiled
alone and linked against the same libwebp 1.6.0 static libraries and imageio objects (x64 Native Tools prompt):
  set SRC=..\\_ext\\libwebp-1.6.0-src\\libwebp-1.6.0
  set B=..\\_ext\\libwebp_1_6_0_build\\release-static\\x64
  cl /nologo /O2 /MT /DNDEBUG /DWIN32 /D_CRT_SECURE_NO_WARNINGS /DWIN32_LEAN_AND_MEAN /DWEBP_USE_THREAD
     /I%SRC% /I%SRC%\\src /c %SRC%\\examples\\cwebp.c
  link /OUT:cwebp.exe cwebp.obj %B%\\obj\\examples\\example_util.obj %B%\\obj\\imageio\\*.obj
     %B%\\lib\\libwebp.lib %B%\\lib\\libwebpdemux.lib %B%\\lib\\libsharpyuv.lib ole32.lib windowscodecs.lib shlwapi.lib
into ..\\_ext\\libwebp_1_6_0_build\\cwebp-nowic\\cwebp.exe (default --cwebp). Its input is a PAM (P7, TUPLTYPE RGB_ALPHA),
read by imageio's pnm decoder into WebPPictureImportRGBA: the RGBA bytes reach the encoder untouched.
Every variant without near-lossless is also encoded by Pillow's libwebp 1.6.0 (lossless=True, quality, method, exact)
and the script asserts the two files are identical (two builds of the same library agree).

Writes into SpawnDev.Codecs.Demo.Shared/TestData/WebPLosslessLibwebp/:
  <src>.rgba.gz           the source picture (width x height x 4 bytes, R G B A)
  <src>_<variant>.webp    cwebp's file
  manifest.tsv            name, source, width, height, quality, method, exact (0/1), near_lossless, z (-1 = no -z), size
Variants: q75 at methods 0..6 and -z 0..9 for every source; a quality x method grid (0, 20, 50, 74.9, 90, 99.5, 100) for
the larger sources; -exact; -near_lossless 0 / 40 / 60 / 80 for the non-palette sources.

With --timing DIR, writes 512x352 sources (photo crop, mask) and their m0 / m4 / m6 files into DIR instead (not committed;
`lossless-ref-check DIR` verifies and times them).
"""
import argparse
import gzip
import io
import os
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image, features

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "SpawnDev.Codecs.Demo.Shared", "TestData", "WebPLosslessLibwebp")
APPLE = os.path.join(REPO, "SpawnDev.Codecs.Demo.Shared", "TestData", "PngPhoto", "sdturbo_apple_512_rgb.png")
CWEBP = os.path.normpath(os.path.join(REPO, "..", "_ext", "libwebp_1_6_0_build", "cwebp-nowic", "cwebp.exe"))

PRESETS = [(0, 0), (1, 20), (2, 25), (3, 30), (3, 50), (4, 50), (4, 75), (4, 90), (5, 90), (6, 100)]  # kLosslessPresets


def apple():
    return np.asarray(Image.open(APPLE).convert("RGB"), np.uint8)


def rgba_of(rgb, alpha=None):
    h, w = rgb.shape[:2]
    out = np.zeros((h, w, 4), np.uint8)
    out[..., :3] = rgb
    out[..., 3] = 255 if alpha is None else alpha
    return np.ascontiguousarray(out)


def palette_image(w, h, n, rnd, with_transparent=False, block=3):
    rgb = rnd.choice(1 << 24, n, replace=False)  # n distinct colours
    cols = np.zeros((n, 4), np.uint8)
    cols[:, 0], cols[:, 1], cols[:, 2], cols[:, 3] = rgb >> 16, (rgb >> 8) & 255, rgb & 255, 255
    if with_transparent:
        cols[0] = (0, 0, 0, 0)
        cols[1, 3] = 128
    idx = rnd.randint(0, n, ((h + block - 1) // block, (w + block - 1) // block))
    idx = np.kron(idx, np.ones((block, block), int))[:h, :w]
    idx.flat[:n] = np.arange(n)  # every colour used
    return np.ascontiguousarray(cols[idx])


def synthetic_photo(w, h, seed):
    r = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    a = np.zeros((h, w, 3), np.float64)
    a[..., 0] = 128 + 100 * np.sin(xx / 9.0 + seed) * np.cos(yy / 13.0)
    a[..., 1] = 128 + 80 * np.sin(yy / 7.0 - seed) + 30 * np.sin(xx / 4.0)
    a[..., 2] = 255 * ((xx / max(w, 1) + yy / max(h, 1)) / 2)
    for _ in range(6):
        cx, cy = r.integers(0, max(w, 1)), r.integers(0, max(h, 1))
        rad = r.integers(2, max(3, min(w, h) // 3 + 2))
        m = (xx - cx) ** 2 + (yy - cy) ** 2 < rad * rad
        a[m] = r.integers(0, 256, 3)
    a += r.normal(0, 7, a.shape)
    return np.clip(a, 0, 255).astype(np.uint8)


def sources():
    rnd = np.random.RandomState(1208)
    ph = apple()
    out = []

    def add(name, a, core=False, nl=False, alpha=False):
        a = np.ascontiguousarray(a.astype(np.uint8))
        assert a.ndim == 3 and a.shape[2] == 4
        out.append(dict(name=name, rgba=a, core=core, nl=nl, alpha=alpha))

    # photo-like: crops of a real (SD-Turbo) photo, opaque and with alpha (soft disc, varied RGB under alpha 0)
    add("photo_96x64", rgba_of(ph[200:264, 180:276]), core=True, nl=True)
    crop = ph[300:360, 100:180]
    yy, xx = np.mgrid[0:60, 0:80]
    d = np.sqrt((xx - 40.0) ** 2 + (yy - 30.0) ** 2)
    add("photoa_80x60", rgba_of(crop, np.clip((26 - d) * 40, 0, 255)), core=True, nl=True, alpha=True)
    sp = synthetic_photo(64, 48, 3)
    al = np.where((np.mgrid[0:48, 0:64][1] // 8) % 3 == 0, 0, 255)
    add("synth_64x48", rgba_of(sp, al), core=True, nl=True, alpha=True)
    # graphics: few colours (palette <= 16, <= 256 incl. a transparent zero colour, exactly 256, above 256)
    add("pal2_40x24", palette_image(40, 24, 2, rnd))
    add("pal4_45x33", palette_image(45, 33, 4, rnd, with_transparent=True), alpha=True)
    add("pal16_64x40", palette_image(64, 40, 16, rnd, block=4), core=True)
    add("pal48_50x30", palette_image(50, 30, 48, rnd, with_transparent=True, block=2), core=True, alpha=True)
    add("pal256_64x64", palette_image(64, 64, 256, rnd, block=2), core=True)
    add("pal300_60x40", palette_image(60, 40, 300, rnd, block=2), nl=True)
    # transparency with varied RGB under alpha 0
    t = rnd.randint(0, 256, (40, 60, 4)).astype(np.uint8)
    t[..., 3] = np.where(rnd.rand(40, 60) < 0.5, 0, np.where(rnd.rand(40, 60) < 0.5, 255, 77))
    t[10:30, 15:45, 3] = 0
    add("trans_60x40", t, core=True, nl=True, alpha=True)
    # noise, gradients, grey (red / blue zero after subtract-green)
    add("noise_33x29", rnd.randint(0, 256, (29, 33, 4)), nl=True, alpha=True)
    add("noiseo_40x30", rgba_of(rnd.randint(0, 256, (30, 40, 3))), nl=True)
    yy, xx = np.mgrid[0:30, 0:100]
    g = np.stack([xx * 255 // 99, yy * 255 // 29, (xx + yy) * 255 // 128], -1)
    add("grad_100x30", rgba_of(g, 255 - xx * 2), core=True, nl=True, alpha=True)
    grey = ph[50:100, 300:370].mean(axis=2).astype(np.uint8)
    add("gray_70x50", rgba_of(np.stack([grey] * 3, -1)), core=True, nl=True)
    # sizes
    add("one_1x1", np.array([[[10, 200, 30, 255]]]))
    add("two_2x2", rnd.randint(0, 256, (2, 2, 4)), alpha=True)
    add("tall_1x37", rgba_of(ph[100:137, 250:251]))
    add("wide_41x1", rgba_of(ph[260:261, 100:141]))
    add("odd_7x5", rnd.randint(0, 256, (5, 7, 4)), alpha=True)
    add("wide_130x3", rgba_of(ph[400:403, 50:180]), nl=True)
    # near-lossless preprocessing (VP8ApplyNearLossless) runs only for the direct / subtract-green configurations of a
    # picture >= 64 pixels on a side: noisy pictures where AnalyzeEntropy picks them, with smooth parts and alpha
    r2 = np.random.RandomState(77)
    nz = r2.randint(0, 256, (48, 80, 4)).astype(np.uint8)
    nz[:, 40:, :3] = (np.mgrid[0:48, 0:40][1] * 6)[..., None] + r2.randint(0, 3, (48, 40, 1))
    nz[..., 3] = np.where(r2.rand(48, 80) < 0.2, 0, np.where(r2.rand(48, 80) < 0.5, 255, 200))
    add("noisenl_80x48", nz, nl=True, alpha=True)
    add("noisenlo_96x40", rgba_of(r2.randint(0, 256, (40, 96, 3)) // 4 * 4 + r2.randint(0, 2, (40, 96, 3))), nl=True)
    return out


def variants(src):
    v = []  # (quality, method, exact, near_lossless, z)
    for m in range(7):
        v.append((75, m, 0, 100, -1))
    for z in range(10):
        v.append((PRESETS[z][1], PRESETS[z][0], 0, 100, z))
    if src["core"]:
        for q in (0, 20, 50, 74.9, 90, 99.5, 100):
            for m in range(7):
                v.append((q, m, 0, 100, -1))
    if src["alpha"]:
        for m in (0, 2, 4, 6):
            v.append((75, m, 1, 100, -1))
        v.append((100, 6, 1, 100, -1))
    if src["nl"]:
        for nl in (0, 40, 60, 80):
            for m in (0, 4, 6):
                v.append((75, m, 0, nl, -1))
        v.append((100, 6, 0, 40, -1))
        v.append((90, 5, 0, 60, -1))
        if src["alpha"]:
            v.append((75, 4, 1, 60, -1))
    return v


def variant_name(q, m, exact, nl, z):
    if z >= 0:
        return f"z{z}"
    qs = ("%g" % q).replace(".", "p")
    s = f"q{qs}_m{m}"
    if exact:
        s += "_exact"
    if nl < 100:
        s += f"_nl{nl}"
    return s


def write_pam(path, rgba):
    h, w = rgba.shape[:2]
    hdr = b"P7\nWIDTH %d\nHEIGHT %d\nDEPTH 4\nMAXVAL 255\nTUPLTYPE RGB_ALPHA\nENDHDR\n" % (w, h)
    with open(path, "wb") as f:
        f.write(hdr + rgba.tobytes())


def cwebp(cwebp_exe, pam, out, q, m, exact, nl, z):
    args = [cwebp_exe, "-quiet"]
    if z >= 0:
        args += ["-z", str(z)]
    else:
        args += ["-lossless", "-q", "%g" % q, "-m", str(m)]
    if exact:
        args.append("-exact")
    if nl < 100:
        args += ["-near_lossless", str(nl)]
    args += [pam, "-o", out]
    subprocess.run(args, check=True)
    return open(out, "rb").read()


def pillow(rgba, q, m, exact):
    b = io.BytesIO()
    Image.fromarray(rgba, "RGBA").save(b, "WEBP", lossless=True, quality=q, method=m, exact=bool(exact))
    return b.getvalue()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cwebp", default=CWEBP)
    ap.add_argument("--timing", help="write the 512x352 timing sources and their m0 / m4 / m6 files into this folder")
    args = ap.parse_args()
    assert features.version("webp") == "1.6.0", f"Pillow's libwebp is {features.version('webp')}, need 1.6.0"
    ver = subprocess.run([args.cwebp, "-version"], capture_output=True, text=True, check=True).stdout.split()[0]
    assert ver == "1.6.0", ver
    if args.timing:
        out_dir = args.timing
        ph = apple()
        blocks = (np.random.RandomState(1208).rand(352 // 8, 512 // 8) > 0.7).astype(np.uint8) * 255
        mask = np.kron(blocks, np.ones((8, 8), np.uint8))
        srcs = [dict(name="photo_512x352", rgba=rgba_of(ph[80:432, 0:512])),
                dict(name="mask_512x352", rgba=rgba_of(np.zeros((352, 512, 3), np.uint8) + 255, mask))]
        var = lambda s: [(75, m, 0, 100, -1) for m in (0, 4, 6)]
    else:
        out_dir = OUT
        srcs = sources()
        var = variants
    os.makedirs(out_dir, exist_ok=True)
    rows = []
    total = 0
    checked = 0
    with tempfile.TemporaryDirectory() as tmp:
        for s in srcs:
            name, rgba = s["name"], s["rgba"]
            h, w = rgba.shape[:2]
            with gzip.GzipFile(os.path.join(out_dir, name + ".rgba.gz"), "wb", mtime=0) as g:
                g.write(rgba.tobytes())
            pam = os.path.join(tmp, name + ".pam")
            write_pam(pam, rgba)
            seen = set()
            for (q, m, exact, nl, z) in var(s):
                vn = variant_name(q, m, exact, nl, z)
                if vn in seen:
                    continue
                seen.add(vn)
                fname = f"{name}_{vn}"
                data = cwebp(args.cwebp, pam, os.path.join(out_dir, fname + ".webp"), q, m, exact, nl, z)
                if nl == 100 and float(q) == int(q):
                    assert pillow(rgba, q, m, exact) == data, f"{fname}: Pillow's libwebp 1.6.0 and cwebp disagree"
                    checked += 1
                rows.append(f"{fname}\t{name}\t{w}\t{h}\t{q:g}\t{m}\t{exact}\t{nl}\t{z}\t{len(data)}")
                total += len(data)
    with open(os.path.join(out_dir, "manifest.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(f"{len(rows)} files ({total} bytes) from {len(srcs)} sources into {out_dir}; {checked} cross-checked with Pillow")


if __name__ == "__main__":
    sys.exit(main())

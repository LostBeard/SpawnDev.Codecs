#!/usr/bin/env python3
"""
Generates TestData/Quant/ for the tests of Images/ColorQuantizerGpu.cs with color_quantizer.py, which has the same algorithm in numpy:

  <picture>.rgba8            the pictures, RGBA8
  cases.json                 per case: its pictures, the number of colours asked for, the alpha threshold (-1: alpha counts), the limits if they
                             are not the usual ones, and what must come out: the palette (0xAARRGGBB, ascending) and the strength of ordered
                             dithering
  <case>.d<dither>.idx8      the palette's index for every pixel of the case's first picture: 0 nearest, 1 ordered, 2 Floyd and Steinberg

It also prints how the palettes compare with Pillow's (median cut improved by its k-means for opaque pictures, its octree for the others).

Run:   python -P scripts/images/make_quantizer_fixtures.py        (needs numpy + pillow; numba makes it faster)
"""
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.append(HERE)
import color_quantizer as cq

DATA = os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData")
OUT = os.path.join(DATA, "Quant")
W, H = 128, 72


def pictures():
    rng = np.random.default_rng(0x51554E54)
    photo = Image.open(os.path.join(DATA, "bbb_first_frame_visual.png")).convert("RGB").resize((W, H), Image.Resampling.BOX)
    rgb = np.asarray(photo, np.uint8)
    y, x = np.mgrid[0:H, 0:W]

    def with_alpha(colours, alpha):
        return np.dstack([colours, np.broadcast_to(alpha, (H, W))]).astype(np.uint8)

    far = np.hypot((x - W / 2) / (W / 2), (y - H / 2) / (H / 2))
    soft = np.clip(np.rint((1.15 - far) * 340), 0, 255)
    ten = rng.integers(0, 256, (10, 4))
    ten[:4, 3], ten[4, 3] = 255, 0
    return {
        "photo": with_alpha(rgb, 255),
        "mirrored": with_alpha(rgb[::-1, ::-1], 255),
        "cut": with_alpha(rgb, np.where((x // 12 + y // 9) % 5 == 0, 0, 255)),
        "soft": with_alpha(rgb, soft),
        "fade": with_alpha(rgb, 1 + x * 253 // (W - 1)),
        "noise": rng.integers(0, 256, (H, W, 4)).astype(np.uint8),
        "clear": with_alpha(rng.integers(0, 256, (H, W, 3)), 0),
        "ten": ten[rng.integers(0, 10, (H, W))].astype(np.uint8),
    }


def quality(rgba, palette, indices):
    p = cq.points_of(rgba, -1)
    d = p - cq.premultiplied(palette)[indices.reshape(-1)]
    error = ((d[:, :3] ** 2).mean() + ((d[:, :3] - d[:, 3:]) ** 2).mean()) / 2
    return 99.0 if error == 0 else 10 * np.log10(65025 / error)


def pillow(rgba, colours):
    if (rgba[..., 3] == 255).all():
        im = Image.fromarray(rgba[..., :3]).quantize(colours, Image.Quantize.MEDIANCUT, kmeans=1, dither=Image.Dither.NONE)
    else:
        im = Image.fromarray(rgba).quantize(colours, Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE)
    p, q = cq.points_of(rgba, -1), cq.points_of(np.asarray(im.convert("RGBA")), -1)
    error = (((p - q)[:, :3] ** 2).mean() + (((p - q)[:, :3] - (p - q)[:, 3:]) ** 2).mean()) / 2
    return 99.0 if error == 0 else 10 * np.log10(65025 / error)


def main():
    os.makedirs(OUT, exist_ok=True)
    for f in os.listdir(OUT):
        os.remove(os.path.join(OUT, f))
    all_pictures = pictures()
    usual = (cq.MAX_WEIGHT, cq.MAX_COUNTED, cq.SAMPLES, cq.PER_LAUNCH)
    small = (1500, 1 << 25, 2500, 1000)        # weights rounded by the hash, every 4th pixel in the last rounds, many launches
    smaller = (1500, 5000, 1000, 1000)         # and only every second pixel counted
    cases = [        # name, pictures, colours, threshold, limits, dithers
        ("photo_256", ["photo"], 256, -1, usual, (0, 1, 2)),
        ("photo_16", ["photo"], 16, -1, usual, (0, 1, 2)),
        ("photo_5", ["photo"], 5, -1, usual, ()),
        ("photo_1", ["photo"], 1, -1, usual, (0,)),
        ("cut_256", ["cut"], 256, -1, usual, (0, 1, 2)),
        ("cut_7", ["cut"], 7, -1, usual, (2,)),
        ("cut_2", ["cut"], 2, -1, usual, ()),
        ("cut_1", ["cut"], 1, -1, usual, (0,)),
        ("soft_256", ["soft"], 256, -1, usual, (0, 1, 2)),
        ("soft_16", ["soft"], 16, -1, usual, (0, 1, 2)),
        ("soft_2", ["soft"], 2, -1, usual, (2,)),
        ("fade_32", ["fade"], 32, -1, usual, (0, 1, 2)),
        ("noise_100", ["noise"], 100, -1, usual, (0, 1, 2)),
        ("clear_4", ["clear"], 4, -1, usual, (0, 1, 2)),
        ("ten_64", ["ten"], 64, -1, usual, (0, 2)),
        ("ten_6", ["ten"], 6, -1, usual, ()),
        ("three_pictures_200", ["photo", "soft", "mirrored"], 200, -1, usual, (0,)),
        ("soft_above_100", ["soft"], 255, 100, usual, ()),
        ("noise_without_alpha", ["noise"], 256, 0, usual, (0, 1, 2)),
        ("photo_small_limits", ["photo"], 256, -1, small, (0, 1)),
        ("soft_smaller_limits", ["soft", "photo"], 60, -1, smaller, ()),
        ("noise_smaller_limits", ["noise"], 256, -1, smaller, ()),
    ]
    out = []
    for name, names, colours, threshold, limits, dithers in cases:
        cq.MAX_WEIGHT, cq.MAX_COUNTED, cq.SAMPLES, cq.PER_LAUNCH = limits
        source = [all_pictures[n] for n in names]
        palette, strength = cq.search(source, colours, threshold)
        first = source[0].copy()
        if threshold >= 0:
            first[..., 3] = 255
        note = []
        for dither in dithers:
            indices = cq.remap(first, palette, dither, strength)
            indices.astype(np.uint8).tofile(os.path.join(OUT, f"{name}.d{dither}.idx8"))
            shown = palette[indices]
            if threshold < 0 and colours > 2:
                assert (shown[first[..., 3] == 255][:, 3] == 255).all() and (shown[first[..., 3] == 0][:, 3] == 0).all(), name
            note.append(f"d{dither} {quality(first, palette, indices):.2f}")
        ints = [int(c[3]) << 24 | int(c[0]) << 16 | int(c[1]) << 8 | int(c[2]) for c in palette]
        out.append(dict(name=name, pictures=names, width=W, height=H, colours=colours, threshold=threshold,
                        limits=None if limits == usual else list(limits), strength=strength, dithers=list(dithers), palette=ints))
        theirs = f", Pillow {pillow(first, colours):.2f}" if threshold < 0 and len(names) == 1 else ""
        print(f"{name}: {len(palette)} colours, strength {strength / 16:.1f}; dB: {', '.join(note)}{theirs}")
    for name, p in all_pictures.items():
        p.tofile(os.path.join(OUT, name + ".rgba8"))
    with open(os.path.join(OUT, "cases.json"), "w", newline="\n") as fp:
        json.dump(out, fp)


if __name__ == "__main__":
    main()

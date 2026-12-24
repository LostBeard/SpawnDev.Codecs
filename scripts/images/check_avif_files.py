"""libavif's opinion of the AVIF files this library's encoder writes.

    CODECS_DUMP_DIR=<folder> SpawnDev.Codecs.DemoConsole.exe VelocityCodecsTests.AvifEncoderGpu_
    py -3.13 scripts/images/check_avif_files.py <folder>/avif

Every file is opened with Pillow (libavif inside): size, frames, times, transparency, metadata; and its pixels are compared with the source and with
what this library's decoder reads (<name>.shown.rgba). libavif's own conversion to RGB is a few steps off the exact one, so the pixels may differ a
little; the distance to the source must not. ffprobe has to read every file too.
"""
import pathlib
import subprocess
import sys

import numpy as np
from PIL import Image, features


def psnr(a, b, seen):
    d = (a[..., :3].astype(float) - b[..., :3])[seen]
    square = (d * d).mean() if d.size else 0
    return 99.0 if square == 0 else 10 * np.log10(255 * 255 / square)


folder = pathlib.Path(sys.argv[1])
print("Pillow", Image.__version__, "libavif", features.version("avif"))
bad = 0
for path in sorted(folder.glob("*.avif")):
    source, shown = (np.frombuffer(path.with_suffix(kind).read_bytes(), np.uint8) for kind in (".source.rgba", ".shown.rgba"))
    problems = []
    with Image.open(path) as im:
        w, h = im.size
        frames = getattr(im, "n_frames", 1)
        turned = im.getexif().get(0x112, 1)
        extra = [k for k in ("icc_profile", "exif", "xmp") if im.info.get(k)]
        source, shown = (x.reshape(-1, h, w, 4) for x in (source, shown))
        if len(source) != frames:
            problems.append(f"{frames} frames of {len(source)}")
        times, levels, most = [], [], 0
        for k in range(min(frames, len(source))):
            im.seek(k)
            got = np.asarray(im.convert("RGBA")).astype(int)
            times.append(im.info.get("duration"))
            seen = source[k][..., 3] > 0
            ours, theirs = psnr(shown[k], source[k], seen), psnr(got, source[k], seen)
            levels.append(f"{theirs:.1f} ({ours:.1f})")
            if theirs < ours - 0.7 and np.abs(got - shown[k].astype(int))[seen].max() > 1:   # (one step each costs a good picture more than that)
                problems.append(f"frame {k}: libavif shows {theirs:.2f} dB, this library {ours:.2f} dB")
            if (got[..., 3] != shown[k][..., 3]).any():
                problems.append(f"frame {k}: another alpha")
            most = max(most, int(np.abs(got[..., :3] - shown[k][..., :3])[seen].max(initial=0)))
    probe = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,width,height,nb_frames", "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    if probe.returncode or probe.stderr.strip():
        problems.append("ffprobe: " + probe.stderr.strip())
    bad += bool(problems)
    print(f"{'BAD' if problems else 'ok '} {path.stem}: {frames} frame(s), times {times}, orientation {turned}, {extra}, dB {' '.join(levels)}, at most {most} apart; {' | '.join(problems)}")
print(bad, "bad files")
sys.exit(bad != 0)

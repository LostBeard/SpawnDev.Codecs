"""Fixtures for the size and the way a film is to be shown (LoadedVideo.DisplaySize, Rotation): TestData/LoadVideoDisplay, 4 pictures of 64x48 in VP9, by FFmpeg.

expected.tsv: file, display width, display height, degrees clockwise. nopasp.mp4 has the pasp box's name changed, so that only the track header has the size.

Usage: python make_display_fixtures.py <output folder>    (ffmpeg with libvpx on PATH)
"""
import os, subprocess, sys

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], check=True)


def at(name):
    return os.path.join(OUT, name)


rows = []
ffmpeg("-f", "lavfi", "-i", "testsrc2=s=64x48:r=10:d=0.4", "-vf", "setsar=4/3", "-c:v", "libvpx-vp9", "-b:v", "60k", "-fflags", "+bitexact", "-flags", "+bitexact", at("wide.mp4"))
rows.append(("wide.mp4", 85, 48, 0))
for name, args, row in (("wide.webm", [], (85, 48, 0)), ("turn270.mp4", ["-display_rotation", "90"], (85, 48, 270)), ("turn90.mp4", ["-display_rotation", "-90"], (85, 48, 90)),
                        ("turn180.mp4", ["-display_rotation", "180"], (85, 48, 180)), ("turn90.mkv", ["-display_rotation", "-90"], (85, 48, 90)),
                        ("mirrored.mp4", ["-display_rotation", "0", "-display_hflip"], (85, 48, 0))):
    ffmpeg(*args, "-i", at("wide.mp4"), "-c", "copy", "-fflags", "+bitexact", at(name))
    rows.append((name, *row))
data = open(at("wide.mp4"), "rb").read()
assert data.count(b"pasp") == 1
open(at("nopasp.mp4"), "wb").write(data.replace(b"pasp", b"free"))
rows.append(("nopasp.mp4", 85, 48, 0))
open(at("expected.tsv"), "w", newline="\n").write("".join("\t".join(map(str, r)) + "\n" for r in rows))
print(len(rows), "files,", sum(os.path.getsize(at(r[0])) for r in rows), "bytes")

"""Compares GDeflateCompressorGpu with Microsoft's reference (gdeflate_reference.py) on files: the DemoConsole's `gdeflate-encode` writes each of them at every level.

Levels 0 to 12 must have the reference's bytes; level -1 (codes only), which the reference does not have, must decode with it.

Usage: py -3.13 -P check_gdeflate_encoder.py <DemoConsole.exe> [cpu|cuda|opencl] [files...]     exit 0 = all right
Without files: this repository's test videos and pictures.
"""
import os
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gdeflate_reference as ref  # noqa: E402

TESTDATA = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData"))
console, backend = sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "cpu"
files = sys.argv[3:] or [os.path.join(TESTDATA, name) for name in ("Big_Buck_Bunny_180_10s.webm", "bbb_first_frame.yuv", "bbb_180_2s.ivf")]
bad = 0
with tempfile.TemporaryDirectory(prefix="gdenc_") as folder:
    ours = os.path.join(folder, "ours.gdf")
    for path in files:
        raw, sizes = open(path, "rb").read(), []
        for level in range(-1, 13):
            subprocess.run([console, "gdeflate-encode", path, ours, str(level), backend], check=True, capture_output=True)
            stream = open(ours, "rb").read()
            sizes.append(len(stream))
            if ref.decode(stream, len(raw)) != raw:
                bad += 1
                print(f"FAIL {path} level {level}: the reference does not decode it to the file")
            elif level >= 0 and stream != ref.encode(raw, level):
                bad += 1
                print(f"FAIL {path} level {level}: not the reference's bytes")
        print(f"{os.path.basename(path):32} {len(raw):>10}  codes only, stored, 1 to 12: {sizes}")
print("all right" if bad == 0 else f"{bad} streams wrong")
sys.exit(1 if bad else 0)

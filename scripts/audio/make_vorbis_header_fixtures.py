"""Writes the header packets of libvorbis for a grid of settings, to compare VorbisEncoderSetup with.

    py -3.13 scripts/audio/make_vorbis_header_fixtures.py [ffmpeg]

It runs the ffmpeg program (with libvorbis 1.3.7) as a black box on a tenth of a second of sound for each case and takes the three header packets from the Ogg file.

Output: TestData/Vorbis/libvorbis_headers.gz in the test project: for every case a text line of `name=value` settings, then the identification packet and the setup packet:
    int32 n; n x { int32 length, line (UTF-8); int32 length, identification packet; int32 length, setup packet }
The qualities are multiples of a half, for ffmpeg keeps a quality in steps of 1/118.
"""
import gzip, pathlib, struct, subprocess, sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT = ROOT / "SpawnDev.Codecs.Demo.Shared/TestData/Vorbis/libvorbis_headers.gz"
FFMPEG = sys.argv[1] if len(sys.argv) > 1 else "ffmpeg"


def packets(data, count):
    out, part, at = [], b"", 0
    while len(out) < count and data[at:at + 4] == b"OggS":
        n = data[at + 26]
        lacing = data[at + 27:at + 27 + n]
        at += 27 + n
        for size in lacing:
            part += data[at:at + size]
            at += size
            if size < 255:
                out.append(part)
                part = b""
    return out


def case(settings):
    args = [FFMPEG, "-v", "error", "-f", "lavfi", "-i", f"anoisesrc=r={settings['rate']}:d=0.1", "-ac", str(settings["channels"]), "-c:a", "libvorbis"]
    # not -q:a, which takes a quality below 0 as "not set" and then encodes with 3
    if "quality" in settings: args += ["-flags:a", "+qscale", "-global_quality:a", str(round(settings["quality"] * 118))]
    for name, option in (("bitrate", "-b:a"), ("min", "-minrate"), ("max", "-maxrate"), ("lowpass", "-cutoff"), ("impulse", "-iblock")):
        if name in settings: args += [option, str(settings[name])]
    run = subprocess.run(args + ["-f", "ogg", "-"], capture_output=True)
    p = packets(run.stdout, 3) if run.returncode == 0 else []
    if len(p) < 3 or p[0][:7] != b"\x01vorbis": return settings, b"", b"", b""
    return settings, p[0], p[1], p[2]


cases = []
for rate in (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000, 96000, 192000):
    for channels in (1, 2, 6):
        for quality in (-1, 0, 3, 5.5, 10):
            cases.append(dict(rate=rate, channels=channels, quality=quality))
for channels in (3, 4, 5, 7, 8):
    for rate in (16000, 44100, 48000):
        for quality in (0, 4, 8):
            cases.append(dict(rate=rate, channels=channels, quality=quality))
for quality in (-0.5, 1, 2, 2.5, 4, 5, 6, 7, 8, 9, 9.5):
    for channels in (1, 2):
        cases.append(dict(rate=44100, channels=channels, quality=quality))
for channels, bitrates in ((1, (32000, 45000, 64000, 96000, 160000, 240000)), (2, (48000, 64000, 96000, 128000, 192000, 256000, 320000, 450000)), (6, (192000, 256000, 384000, 640000))):
    for bitrate in bitrates:
        cases.append(dict(rate=44100, channels=channels, bitrate=bitrate))
        cases.append(dict(rate=48000, channels=channels, bitrate=bitrate))
        cases.append(dict(rate=44100, channels=channels, bitrate=bitrate, max=bitrate * 5 // 4))
        cases.append(dict(rate=44100, channels=channels, bitrate=bitrate, min=bitrate * 3 // 4))
        cases.append(dict(rate=44100, channels=channels, bitrate=bitrate, min=bitrate, max=bitrate))
for rate, channels, bitrate in ((8000, 1, 16000), (8000, 2, 24000), (11025, 1, 24000), (16000, 1, 32000), (16000, 2, 48000), (22050, 2, 64000), (32000, 2, 96000)):
    cases.append(dict(rate=rate, channels=channels, bitrate=bitrate))
    cases.append(dict(rate=rate, channels=channels, bitrate=bitrate, max=bitrate * 5 // 4))
for lowpass in (3000, 8000, 15500, 20000):
    cases.append(dict(rate=44100, channels=2, quality=4, lowpass=lowpass))
    cases.append(dict(rate=44100, channels=1, quality=6, lowpass=lowpass))
for impulse in (-6, -15):
    cases.append(dict(rate=44100, channels=2, quality=4, impulse=impulse))

with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(case, cases))
blob = struct.pack("<i", len(results))
vendors = set()
for settings, identification, comment, setup in results:
    line = " ".join(f"{k}={v}" for k, v in settings.items()).encode()
    for part in (line, identification, setup): blob += struct.pack("<i", len(part)) + part
    if comment: vendors.add(comment[11:11 + struct.unpack("<i", comment[7:11])[0]].decode())
    if not identification: sys.exit("ffmpeg refused " + line.decode())
packed = gzip.compress(blob, 9, mtime=0)
print(len(results), "cases,", len(blob), "B,", len(packed), "B packed; vendor", vendors)
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_bytes(packed)

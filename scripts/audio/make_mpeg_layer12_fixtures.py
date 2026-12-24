"""Fixtures for Layers I and II of MPEG audio (MP1, MP2; Mp3DecoderGpu), each with minimp3's decode of it.

  <case>.mpa          the file
  <case>.f32.gz       minimp3's decode (scripts/audio/minimp3_ref.c), interleaved float32 little-endian, gzip
  manifest.tsv        case, layer, rate, channels, samples per channel, FFmpeg's largest difference from minimp3
  sound.<ending>      one MP2 file put into WAV, Wave64, Matroska, MP4 and CAF by FFmpeg without coding it again

Two kinds of cases. The enc_ files are from FFmpeg's MP2 encoder (a black box): every table of bit allocations by its rate and bitrate. It writes no Layer I, no joint stereo, no CRC
and no free format, so the rnd_ files are frames of random bits behind headers made here: any allocation that fits the frame, any scale factor, any sample is a valid frame.
The two forbidden values (allocation 15 of Layer I, scale factor 63) are left out, and the CRC is right.

Usage: python -I make_mpeg_layer12_fixtures.py <minimp3_ref.exe> <output folder>    (ffmpeg on PATH; numpy)
"""
import gzip, os, random, subprocess, sys, tempfile

import numpy as np

REF, OUT = sys.argv[1:3]
os.makedirs(OUT, exist_ok=True)
TMP = tempfile.mkdtemp(prefix="mpa-fx-")
RATES = [44100, 48000, 32000]
KBPS = {(1, 1): [0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448], (1, 2): [0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384],
        (2, 1): [0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256], (2, 2): [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160]}
# ISO/IEC 11172-3 table B.2 and 13818-3 table B.1: for runs of subbands the width of the allocation and the steps of each value (0: no samples)
A = [0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767, 65535]
B = [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 65535]
C, D = [0, 3, 5, 7, 9, 15, 31, 65535], [0, 3, 5, 65535]
E = [0, 3, 5, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767]
F = [0, 3, 5, 7, 9, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383]


def tables(version, layer, rate, kbps, channels):
    if layer == 1:
        return [[0, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095, 8191, 16383, 32767]] * 32
    if version != 1:
        return [F] * 4 + [E[:8]] * 7 + [E[:4]] * 19
    each = kbps // channels if kbps else 192
    if each < 56:
        return [E] * 2 + [E[:8]] * ((12 if rate == 32000 else 8) - 2)
    return ([A] * 3 + [B] * 8 + [C] * 12 + [D] * 7)[:30 if each >= 96 and rate != 48000 else 27]


class Bits:
    def __init__(self):
        self.s = []

    def w(self, v, n):
        self.s.append(format(v, f"0{n}b") if n else "")

    def text(self):
        return "".join(self.s)


def crc16(bits):
    c = 0xFFFF
    for b in bits:
        c = ((c << 1) ^ (0x8005 if (c >> 15) ^ (b == "1") else 0)) & 0xFFFF
    return c


def frame(r, version, layer, rate, mode, ext, index, crc, padding, free):
    """version 1 or 2 (MPEG-2.5 has Layer III only); mode 0 stereo, 1 joint, 2 dual, 3 mono; free: the bytes of a frame without padding when index is 0."""
    lsf, channels = version != 1, 1 if mode == 3 else 2
    kbps = KBPS[(2 if lsf else 1, layer)][index]
    base = rate * version
    if index == 0:
        size = free
    elif layer == 1:
        size = 12 * kbps * 1000 // rate * 4
    else:
        size = 144 * kbps * 1000 // rate
    size += padding * (4 if layer == 1 else 1)
    head = Bits()
    head.w(0x7FF, 11); head.w(4 - version if version == 2 else 3, 2); head.w(4 - layer, 2); head.w(0 if crc else 1, 1)
    head.w(index, 4); head.w(RATES.index(base), 2); head.w(padding, 1); head.w(0, 1); head.w(mode, 2); head.w(ext, 2); head.w(0, 4)
    run = tables(version, layer, rate, kbps, channels)
    own = 0 if mode == 3 else len(run) if mode != 1 else min(len(run), 4 * ext + 4)      # subbands with two channels of samples
    slots = 1 if layer == 1 else 3
    room = size * 8 - 32 - (16 if crc else 0)

    def cost(steps):
        return 0 if not steps else {3: 5, 5: 7, 9: 10}[steps] if layer == 2 and steps in (3, 5, 9) else steps.bit_length() * slots

    def width(t):
        return (len(t) + (layer == 1)).bit_length() - 1

    # the allocation: values at random, then subbands emptied at random until the frame holds it
    pick = [[r.randrange(len(t)) for _ in range(2 if b < own else 1)] for b, t in enumerate(run)]
    while True:
        need = sum(width(t) * len(p) for t, p in zip(run, pick))
        for b, (t, p) in enumerate(zip(run, pick)):
            for ch in range(channels):
                if p[min(ch, len(p) - 1)]:
                    need += 6 if layer == 1 else 20      # at most: 2 bits and three factors
            need += sum(cost(t[v]) for v in p) * 12
        if need <= room:
            break
        p = pick[r.randrange(len(pick))]
        p[r.randrange(len(p))] = 0
    body = Bits()
    for t, p in zip(run, pick):
        for v in p:
            body.w(v, width(t))
    info = []
    for b, p in enumerate(pick):
        for ch in range(channels):
            if p[min(ch, len(p) - 1)]:
                info.append(r.randrange(4) if layer == 2 else 2)
    if layer == 2:
        for v in info:
            body.w(v, 2)
    guarded = head.text()[16:] + body.text()
    for v in info:
        for _ in range({0: 3, 1: 2, 2: 1, 3: 2}[v]):
            body.w(r.randrange(63), 6)
    for _ in range(12):
        for t, p in zip(run, pick):
            for v in p:
                steps = t[v]
                if not steps:
                    continue
                if layer == 2 and steps in (3, 5, 9):
                    body.w(r.randrange(steps ** 3), cost(steps))
                else:
                    for _ in range(slots):
                        body.w(r.randrange(steps), steps.bit_length())
    text = head.text() + (format(crc16(guarded), "016b") if crc else "") + body.text()
    text += "".join(r.choice("01") for _ in range(size * 8 - len(text)))       # ancillary data
    return int(text, 2).to_bytes(size, "big")


def rnd(name, version, layer, rate, mode, index, frames, crc=False, padding=False, free=0, vary=False):
    r = random.Random(name)
    most = len(KBPS[(1 if version == 1 else 2, layer)]) - 1
    out = b""
    for f in range(frames):
        i = r.randrange(max(1, most - 4), most + 1) if vary else index
        out += frame(r, version, layer, rate, mode, f % 4 if mode == 1 else 0, i, crc, r.randrange(2) if padding else 0, free)
    cases.append((name, layer, out))


def tones(rate, channels, seconds):
    t = np.arange(int(rate * seconds)) / rate
    g = np.random.default_rng(12)
    x = [0.3 * np.sin(2 * np.pi * f * t * (1 + 0.3 * t)) + 0.15 * np.sin(2 * np.pi * 5.1 * f * t) + 0.05 * g.normal(size=len(t)) * (t % 0.1 < 0.02) for f in (440, 653)[:channels]]
    return np.clip(np.stack(x, 1) * 32767, -32768, 32767).astype("<i2").tobytes()


def ffmpeg(args, data=None):
    p = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", *args], input=data, capture_output=True)
    assert p.returncode == 0, p.stderr.decode()[:500]
    return p.stdout


def enc(name, rate, channels, kbps):
    path = os.path.join(TMP, "e.mp2")
    ffmpeg(["-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "-", "-c:a", "mp2", "-b:a", f"{kbps}k", path], tones(rate, channels, 0.2))
    cases.append((name, 2, open(path, "rb").read()))


cases = []
enc("enc_44_stereo_192", 44100, 2, 192)
enc("enc_48_stereo_256", 48000, 2, 256)
enc("enc_32_stereo_128", 32000, 2, 128)
enc("enc_44_stereo_112", 44100, 2, 112)
enc("enc_44_stereo_64", 44100, 2, 64)
enc("enc_44_mono_384", 44100, 1, 384)
enc("enc_48_mono_32", 48000, 1, 32)
enc("enc_32_mono_48", 32000, 1, 48)
enc("enc_22_stereo_96", 22050, 2, 96)
enc("enc_24_mono_32", 24000, 1, 32)
enc("enc_16_stereo_160", 16000, 2, 160)
rnd("rnd_l1_44_stereo", 1, 1, 44100, 0, 14, 6, padding=True)
rnd("rnd_l1_48_joint_crc", 1, 1, 48000, 1, 9, 8, crc=True)
rnd("rnd_l1_32_mono", 1, 1, 32000, 3, 5, 6)
rnd("rnd_l1_22_dual", 2, 1, 22050, 2, 14, 6, padding=True)
rnd("rnd_l1_16_joint", 2, 1, 16000, 1, 8, 8)
rnd("rnd_l1_free", 1, 1, 44100, 0, 0, 8, free=376, padding=True)
rnd("rnd_l1_rates", 1, 1, 48000, 0, 0, 8, vary=True)
rnd("rnd_l2_44_joint_crc", 1, 2, 44100, 1, 14, 4, crc=True, padding=True)
rnd("rnd_l2_48_joint", 1, 2, 48000, 1, 12, 4)
rnd("rnd_l2_32_joint_low", 1, 2, 32000, 1, 4, 4)
rnd("rnd_l2_44_stereo", 1, 2, 44100, 0, 13, 3, padding=True)
rnd("rnd_l2_44_mono_low", 1, 2, 44100, 3, 1, 4, padding=True)
rnd("rnd_l2_24_joint_crc", 2, 2, 24000, 1, 14, 4, crc=True)
rnd("rnd_l2_16_mono", 2, 2, 16000, 3, 13, 4)
rnd("rnd_l2_22_stereo", 2, 2, 22050, 0, 12, 3, padding=True)
rnd("rnd_l2_free", 1, 2, 48000, 0, 0, 4, free=1100)
rnd("rnd_l2_rates", 1, 2, 48000, 0, 0, 5, vary=True, crc=True)

rows = []
for name, layer, data in cases:
    path, out = os.path.join(OUT, name + ".mpa"), os.path.join(TMP, "o.f32")
    open(path, "wb").write(data)
    line = subprocess.run([REF, path, out], capture_output=True, text=True, check=True).stdout.split()
    channels, rate, samples = map(int, line[:3])
    ref = open(out, "rb").read()
    assert len(ref) == samples * channels * 4
    with open(os.path.join(OUT, name + ".f32.gz"), "wb") as g:
        g.write(gzip.compress(ref, 9, mtime=0))
    a = np.frombuffer(ref, "<f4")
    try:
        b = np.frombuffer(ffmpeg(["-f", "mp3", "-c:a", f"mp{layer}float", "-i", path, "-f", "f32le", "-c:a", "pcm_f32le", "-"]), "<f4")
        d = f"{np.abs(a - b).max():.2e}" if len(a) == len(b) else f"{len(b) // channels} samples"
    except AssertionError as e:
        d = "refused"
    rows.append((name, layer, rate, channels, samples, d))
    print(*rows[-1], len(data), "bytes")
open(os.path.join(OUT, "manifest.tsv"), "w", newline="\n").write("".join("\t".join(map(str, r)) + "\n" for r in rows))

source = os.path.join(TMP, "s.mp2")
ffmpeg(["-f", "s16le", "-ar", "48000", "-ac", "2", "-i", "-", "-c:a", "mp2", "-b:a", "96k", source], tones(48000, 2, 0.15))
open(os.path.join(OUT, "sound.mpa"), "wb").write(open(source, "rb").read())
for ending in ("wav", "w64", "mkv", "mp4", "caf"):
    try:
        ffmpeg(["-i", source, "-c", "copy", "-fflags", "+bitexact", os.path.join(OUT, "sound." + ending)])
    except AssertionError as e:
        print(ending, "not made:", e)
        if os.path.exists(os.path.join(OUT, "sound." + ending)):
            os.remove(os.path.join(OUT, "sound." + ending))

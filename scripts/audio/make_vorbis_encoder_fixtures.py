"""Fixtures for VorbisEncoderGpu: the packets LIBVORBIS 1.3.7 makes from the same sound and settings.

Usage: python make_vorbis_encoder_fixtures.py <vorbisref.dll> [case name prefix [tap folder]]

With a tap folder the fixtures stay as they are, and <tap folder>/<name>.tap gets the tables of the psychoacoustics, libvorbis's own outputs of every stage (_analysis_output, which its source has
under #if 0) and the posts of the floors, for the test VorbisEncoderGpu_Stages (CODECS_VORBIS_TAP=<tap folder>).

  cases.tsv     name, rate, channels, sound, samples of a channel, settings
  packets.gz    for each case: int32 packets, then for each packet int32 length, int32 granule position, int32 last, the bytes (little endian). Without the headers.

The sound is not stored: both sides make it from the voice and the music of TestData/OpusEncSpeech with integers (sound() here, VorbisEncoderSound in the test).

The DLL is libvorbis 1.3.7 (BSD) with strict floating point (/fp:precise), and M_PI, rint and a stable qsort as on Linux (vorbisref/prefix.h). To build it, put scripts/audio/vorbisref beside
the folders libvorbis-1.3.7 and libogg-1.3.5, run make_mapping.py there (mapping0.c with its outputs), make a folder obj, and run build.bat.
It gets the sound in pieces of 1024 samples, as libvorbis's example does.
"""
import array
import ctypes
import gzip
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData"))
OUT = os.path.join(DATA, "VorbisEnc")


class Config(ctypes.Structure):
    _fields_ = [("channels", ctypes.c_int), ("rate", ctypes.c_int), ("managed_setup", ctypes.c_int), ("quality", ctypes.c_float), ("max", ctypes.c_int), ("nominal", ctypes.c_int),
                ("min", ctypes.c_int), ("manage", ctypes.c_int), ("reservoir", ctypes.c_int), ("bias", ctypes.c_double), ("damping", ctypes.c_double), ("lowpass", ctypes.c_double),
                ("iblock", ctypes.c_double), ("coupling", ctypes.c_int), ("piece", ctypes.c_int)]


def sound(sources, kind, rate, channels, count):
    """count samples of each channel, interleaved int16. music, voice, turns (0.7 s of voice, 0.7 s of music), pauses (every third half second is silent), noise (white, full scale), clicks (three a
    second in silence), silence, loud (music, clipped), quiet (music, 6 bits less)."""
    voice, music = sources

    def at(i):  # the source at sample i of the wanted rate, between two samples of its own
        source, of = (voice, 16000) if kind == "voice" or (kind == "turns" and i * 10 // (rate * 7) % 2 == 0) else (music, 48000)
        n, p = len(source), i * of
        k, f = p // rate, p % rate
        return (source[k % n] * (rate - f) + source[(k + 1) % n] * f) // rate

    out = []
    for i in range(count):
        for c in range(channels):
            seed = ((i * channels + c) * 1103515245 + 12345) & 0xFFFFFFFF
            seed = ((seed ^ seed >> 15) * 2246822519) & 0xFFFFFFFF
            noise = (seed >> 16) - 32768
            if kind == "silence":
                v = 0
            elif kind == "noise":
                v = noise
            elif kind == "clicks":
                k = i % (rate // 3) - rate // 9 - c * 3
                v = (28000 if k % 2 == 0 else -20000) >> k // 2 if 0 <= k < 24 else 0
            else:
                v = at(i) if channels == 1 else (at(i) * 3 + at(i + rate)) // 4 if c == 0 else (at(i + c * rate // 2000) + at(i + (c + 1) * rate)) // 2
                if kind == "loud":
                    v *= 6
                elif kind == "quiet":
                    v >>= 6
                elif kind == "pauses" and i * 2 // rate % 3 == 1:
                    v = 0
            out.append(max(-32768, min(32767, v)))
    return out


CASES = []


def case(name, settings="", kind="music", rate=44100, ch=2, count=0):
    CASES.append((name, rate, ch, kind, count or rate * 3 // 2, settings))


# every quality: each picks its own templates, books, noise and tone settings
for q in (-10, 0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 100):
    case(f"q{q}", f"q={q}", "turns")
for q in (-10, 30, 60, 100):
    case(f"mono_q{q}", f"q={q}", "turns", ch=1)
# the rates, with their templates
for rate in (8000, 11025, 16000, 22050, 32000, 48000, 96000):
    case(f"rate{rate}", "q=40", "turns", rate=rate, count=rate if rate > 48000 else 0)
    case(f"rate{rate}_mono", "q=20", "turns", rate=rate, ch=1, count=rate if rate > 48000 else 0)
# channels: 5.1 is coupled, the others are not
for ch in (3, 4, 6, 8):
    case(f"ch{ch}", "q=30", "music", rate=48000, ch=ch, count=36000)
case("ch6_uncoupled", "q=30,coupling=0", "music", ch=6, count=30000)
case("ch6_8k", "q=20", "voice", rate=8000, ch=6)
# what the block switching, the ends and the floors have to do
for kind in ("silence", "noise", "clicks", "pauses", "loud", "quiet", "voice"):
    case(f"{kind}_q30", "q=30", kind)
    case(f"{kind}_q80_mono", "q=80", kind, rate=48000, ch=1)
case("clicks_impulse", "q=50,iblock=-10", "clicks")
case("turns_impulse", "q=50,iblock=-15", "turns")
for count in (1, 2, 63, 64, 500, 1023, 1024, 1025, 2047, 2048, 2049, 3000, 4096, 5000):
    case(f"short{count}", "q=30", "music", count=count)
case("short1_mono_8k", "q=30", "voice", rate=8000, ch=1, count=1)
case("short700_mono_8k", "q=30", "voice", rate=8000, ch=1, count=700)
# settings
case("lowpass", "q=60,lowpass=9000")
case("lowpass_high", "q=30,lowpass=21000")
case("uncoupled", "q=40,coupling=0", "turns")
case("rate_not_held", "nominal=112000,manage=0", "turns")
# held bitrates
case("abr64", "nominal=64000", "turns", count=110000)
case("abr128", "nominal=128000", "turns", count=110000)
case("abr256", "nominal=256000", "turns", count=110000)
case("abr80_mono", "nominal=80000", "turns", ch=1, count=110000)
case("max128", "nominal=112000,max=128000", "turns", count=110000)
case("max_only", "max=96000", "turns", count=110000)
case("min_only", "min=128000", "pauses", count=110000)
case("cbr128", "nominal=128000,min=128000,max=128000", "pauses", count=110000)
case("cbr48_8k", "nominal=32000,min=32000,max=32000", "turns", rate=8000, count=24000)
case("tight", "nominal=128000,max=128000,manage=2,reservoir=20000,bias=.5", "turns", count=110000)
case("bias0", "nominal=96000,max=110000,min=80000,manage=2,reservoir=100000,bias=0", "clicks", count=110000)
case("damping", "nominal=96000,manage=2,reservoir=192000,bias=.1,damping=.3", "turns", count=110000)
case("no_reservoir", "nominal=96000,max=110000,manage=2,reservoir=0", "turns")
case("abr_silence", "nominal=96000", "silence")
case("abr_ch6", "nominal=320000", "music", rate=48000, ch=6, count=48000)
case("abr_short1", "nominal=128000", "music", count=1)


def encode(dll, sources, one, taps=""):
    name, rate, ch, kind, count, settings = one
    s = {k: float(v) for k, v in (part.split("=") for part in settings.split(",") if part)}
    held = any(k in s for k in ("nominal", "min", "max"))
    c = Config(ch, rate, int(held), s.get("q", 30) / 100, int(s.get("max", -1)), int(s.get("nominal", -1)), int(s.get("min", -1)), int(s.get("manage", 1)), int(s.get("reservoir", 0)),
               s.get("bias", .1), s.get("damping", 1.5), s.get("lowpass", 0) / 1000, s.get("iblock", 0), int(s.get("coupling", 1)), 1024)
    pcm = sound(sources, kind, rate, ch, count)
    floats = (ctypes.c_float * len(pcm))(*[v / 32768 for v in pcm])
    cap, most = 1 << 24, 1 << 16
    out, info = (ctypes.c_ubyte * cap)(), (ctypes.c_int * (4 * most))()
    n = dll.vref_encode(ctypes.byref(c), floats, ctypes.c_longlong(count), out, ctypes.c_longlong(cap), info, most, taps.encode())
    if n < 3:
        raise SystemExit(f"{name}: libvorbis says {n}")
    data, at, packets = bytes(out[:sum(info[4 * k] for k in range(n))]), 0, []
    for k in range(n):
        packets.append((data[at:at + info[4 * k]], info[4 * k + 1], info[4 * k + 2]))
        at += info[4 * k]
    return packets[3:]


def main():
    dll = ctypes.CDLL(os.path.abspath(sys.argv[1]))
    prefix, taps = (sys.argv[2] if len(sys.argv) > 2 else ""), (sys.argv[3] if len(sys.argv) > 3 else "")
    sources = []
    for name in ("voice16.s16", "music48.s16"):
        a = array.array("h")
        a.frombytes(open(os.path.join(DATA, "OpusEncSpeech", name), "rb").read())
        sources.append(a.tolist())
    if taps:
        os.makedirs(taps, exist_ok=True)
        for one in CASES:
            if one[0].startswith(prefix):
                packets = encode(dll, sources, one, os.path.join(taps, one[0] + ".tap"))
                print(one[0], len(packets), "packets")
        return
    os.makedirs(OUT, exist_ok=True)
    body, lines = bytearray(), []
    for one in CASES:
        packets = encode(dll, sources, one)
        body += struct.pack("<i", len(packets))
        for data, granule, last in packets:
            body += struct.pack("<iii", len(data), granule, last) + data
        lines.append("\t".join(str(x) for x in one))
        print(f"{one[0]}: {len(packets)} packets, {sum(len(p[0]) for p in packets)} bytes, {sum(len(p[0]) for p in packets) * 8 * one[1] / max(1, packets[-1][1]) / 1000:.1f} kb/s, granule {packets[-1][1]}")
    with open(os.path.join(OUT, "cases.tsv"), "w", newline="\n") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(OUT, "packets.gz"), "wb") as f:
        f.write(gzip.compress(bytes(body), 9, mtime=0))
    print(len(CASES), "cases,", len(body), "bytes")


if __name__ == "__main__":
    main()

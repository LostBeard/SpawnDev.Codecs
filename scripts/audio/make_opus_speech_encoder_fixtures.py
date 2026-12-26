"""Fixtures for the Opus ENCODER's SILK and hybrid modes: the packets LIBOPUS 1.5.2 (fixed point) makes from a real voice and, at complexity 10,
from music, and its final range after each.

Usage: python make_opus_speech_encoder_fixtures.py <opus.dll> <voice.wav> <music.s16> [case name prefix [tap folder]]

With a tap folder (and a libopus that exports opus_dbg_silk_open) the fixtures stay as they are, and <tap folder>/<name>.tap gets the values after each stage of the SILK encoder, for the
test OpusEncoderGpu_SpeechStages_MatchLibopus (CODECS_SILK_TAP=<tap folder>): it tells the first stage and value that differ.

  voice16.s16   the voice: 4 s, 16 kHz, mono, int16 (a LibriVox recording, public domain).
  music48.s16   the music: 4 s, 48 kHz, mono, int16 (from second 14 of a 30 s trailer of Big Buck Bunny, (c) 2008 Blender Foundation, www.bigbuckbunny.org, CC BY 3.0):
                ffmpeg -ss 14 -t 4 -i BigBuckBunny-30.mp4 -ac 1 -ar 48000 -f s16le music48.s16
  cases.tsv     name, rate, channels, application, sound, packets, settings, changes.
                settings: key=value, separated by commas; dur is OPUS_SET_EXPERT_FRAME_DURATION, and us then only what the encoder is given to hear. changes: "packet:key=value,...", separated by "|", made before that packet is encoded.
  <name>.pkt    per packet: uint16 length, uint32 final range, the bytes (little endian).

What the encoder gets is not stored: both sides make it from the voice and the music with integers (sound() here, OpusSpeechSound in the test).
libopus is 1.5.2 built with OPUS_FIXED_POINT, OPUS_BUILD_SHARED_LIBRARY and without intrinsics; BSD. The cases analysis_ are complexity 10, the tonality analysis.
Not in here, for our encoder differs on purpose: a hybrid frame that leaves CELT more than 32768 b/s (libopus's 16-bit gain overflows), and what follows a packet of several frames that goes from
stereo to mono (libopus then stays in mono for good; this script sets the forced channels anew before every packet, which undoes that).
"""
import array
import ctypes
import os
import struct
import sys
import wave

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "OpusEncSpeech"))
APP = {"voip": 2048, "audio": 2049, "lowdelay": 2051}
CTL = {"bitrate": 4002, "maxbw": 4004, "vbr": 4006, "bw": 4008, "cx": 4010, "fec": 4012, "loss": 4014, "dtx": 4016, "cvbr": 4020, "fc": 4022, "signal": 4024, "dur": 4040, "pred": 4042, "mode": 11002}
VALUES = {"auto": -1000, "max": -1, "nb": 1101, "mb": 1102, "wb": 1103, "swb": 1104, "fb": 1105, "voice": 3001, "music": 3002, "silk": 1000, "celt": 1002}
OPUS_RESET_STATE, OPUS_GET_FINAL_RANGE = 4028, 4031
DURATIONS = {5001: 2500, 5002: 5000, 5003: 10000, 5004: 20000, 5005: 40000, 5006: 60000, 5007: 80000, 5008: 100000, 5009: 120000}
DEFAULTS = "us=20000,max=1500,bitrate=auto,vbr=1,cvbr=1,cx=9,bw=auto,maxbw=fb,fec=0,loss=0,dtx=0,fc=auto,signal=auto,dur=5000,pred=0,mode=auto"


def sound(sources, kind, rate, channels, first, count):
    """count samples of each channel from `first` on, interleaved. kind: voice; pauses: 1.2 s of every 4 are silent; hiss: the same, with +-2 of noise there; music; turns: 3 s of voice,
    then 3 of music."""
    voice, music = sources

    def at(i):  # the source at sample i of the wanted rate, between two samples of its own
        source, of = (music, 48000) if kind == "music" or (kind == "turns" and i // rate % 6 >= 3) else (voice, 16000)
        n, p = len(source), i * of
        k, f = p // rate, p % rate
        return (source[k % n] * (rate - f) + source[(k + 1) % n] * f) // rate

    out = []
    for i in range(first, first + count):
        seed = (i * 1103515245 + 12345) & 0xFFFFFFFF
        seed = ((seed ^ seed >> 15) * 2246822519) & 0xFFFFFFFF
        noise = (seed >> 16) - 32768
        silent = kind in ("pauses", "hiss") and rate <= i % (4 * rate) < rate * 11 // 5
        for c in range(channels):
            v = at(i) if channels == 1 else (at(i) * 3 + at(i + rate)) // 4 if c == 0 else (at(i + rate // 2000) * 2 + at(i + 2 * rate) * 2) // 4
            if rate > 16000 and kind != "music":
                v += v * noise >> 18  # something above 8 kHz
            if silent:
                v = 0 if kind == "pauses" else (noise >> 13) // 2
            out.append(max(-32768, min(32767, v)))
    return out


def parse(text):
    return {k: VALUES.get(v, None) if v in VALUES else int(v) for k, v in (part.split("=") for part in text.split(",") if part)}


CASES = []


def case(name, settings, packets, rate=16000, ch=1, app="audio", kind="voice", changes=""):
    CASES.append(dict(name=name, rate=rate, ch=ch, app=app, kind=kind, packets=packets, settings=settings, changes=changes))


# SILK alone: every complexity, bandwidth, input rate and duration
for c in range(10):
    case(f"silk_c{c}", f"mode=silk,bw=wb,bitrate=20000,cx={c}", 40)
for bw, rate in (("nb", 10000), ("mb", 14000), ("wb", 20000)):
    for fs in (8000, 12000, 16000, 24000, 48000):
        if (bw, fs) not in (("mb", 8000), ("wb", 8000), ("wb", 12000)):
            case(f"silk_{bw}_from{fs // 1000}", f"mode=silk,bw={bw},bitrate={rate},cx=5", 30, rate=fs)
for us in (10000, 40000, 60000, 80000, 100000, 120000):
    case(f"silk_{us // 1000}ms", f"mode=silk,bw=wb,bitrate=18000,cx=5,us={us}", max(12, 1000000 // us))
case("silk_durations", "mode=silk,bw=wb,bitrate=18000,cx=3", 48, changes="8:us=60000|14:us=10000|24:us=40000|30:us=20000|38:us=120000|42:us=20000")
# rates and how they are kept
for name, s in (("cbr", "vbr=0"), ("vbr", "cvbr=0"), ("cvbr", "cvbr=1")):
    for rate in (6000, 12000, 24000, 40000):
        case(f"silk_{name}_{rate // 1000}k", f"mode=silk,bw=wb,bitrate={rate},cx=4,{s}", 40)
    case(f"silk_{name}_60ms", f"mode=silk,bw=wb,bitrate=16000,cx=4,us=60000,{s}", 14)
    case(f"silk_{name}_120ms", f"mode=silk,bw=wb,bitrate=16000,cx=4,us=120000,{s}", 8)
case("silk_tight", "mode=silk,bw=wb,bitrate=20000,cx=5,max=30", 40)
case("silk_tighter", "mode=silk,bw=nb,bitrate=8000,cx=5,max=12", 40)
case("silk_max", "mode=silk,bw=wb,bitrate=max,cx=5,max=200", 20)
# stereo
for c in (0, 1, 2, 6, 9):
    case(f"silk_stereo_c{c}", f"mode=silk,bw=wb,bitrate=32000,cx={c}", 30, ch=2)
case("silk_stereo_nb", "mode=silk,bw=nb,bitrate=20000,cx=5", 30, ch=2)
case("silk_stereo_60ms", "mode=silk,bw=wb,bitrate=30000,cx=5,us=60000", 14, ch=2)
case("silk_stereo_cbr", "mode=silk,bw=wb,bitrate=30000,cx=5,vbr=0", 30, ch=2)
case("silk_stereo_low", "mode=silk,bw=wb,bitrate=19000,cx=5,fc=2", 40, ch=2)
case("silk_stereo_mono_stereo", "mode=silk,bw=wb,bitrate=32000,cx=5", 60, ch=2, changes="15:bitrate=12000|35:bitrate=32000")
case("silk_stereo_mono_80ms", "mode=silk,bw=wb,bitrate=32000,cx=5,us=80000", 12, ch=2, changes="4:bitrate=12000|8:bitrate=32000")
case("silk_stereo_forcemono", "mode=silk,bw=wb,bitrate=20000,cx=5,fc=1", 30, ch=2)
# redundant frames, silence, the high-pass, independent packets
for loss in (3, 10, 25):
    case(f"silk_fec_loss{loss}", f"mode=silk,bw=wb,bitrate=24000,cx=5,fec=1,loss={loss}", 40)
case("silk_fec_40ms", "mode=silk,bw=wb,bitrate=24000,cx=5,fec=1,loss=15,us=40000", 20)
case("silk_fec_60ms", "mode=silk,bw=wb,bitrate=24000,cx=5,fec=1,loss=15,us=60000", 14)
case("silk_fec_stereo", "mode=silk,bw=wb,bitrate=40000,cx=5,fec=1,loss=15", 30, ch=2)
case("silk_fec_stereo_60ms", "mode=silk,bw=wb,bitrate=40000,cx=2,fec=1,loss=15,us=60000", 12, ch=2)
case("silk_fec_narrower", "mode=silk,bw=auto,bitrate=13000,cx=5,fec=1,loss=20", 40)
case("silk_fec_onoff", "mode=silk,bw=wb,bitrate=24000,cx=1,fec=1,loss=15", 40, changes="12:fec=0|20:fec=1|30:loss=0")
case("silk_fec_c0", "mode=silk,bw=wb,bitrate=24000,cx=0,fec=1,loss=15", 30)
for us in (10000, 20000, 60000):
    case(f"silk_dtx_{us // 1000}ms", f"mode=silk,bw=wb,bitrate=18000,cx=3,dtx=1,us={us}", 4000000 // us, kind="pauses")
case("silk_dtx_hiss", "mode=silk,bw=wb,bitrate=18000,cx=3,dtx=1", 200, kind="hiss")
case("silk_dtx_cbr", "mode=silk,bw=wb,bitrate=18000,cx=3,dtx=1,vbr=0", 200, kind="pauses")
case("silk_dtx_120ms", "mode=silk,bw=wb,bitrate=18000,cx=3,dtx=1,us=120000", 33, kind="pauses")
case("silk_dtx_stereo", "mode=silk,bw=wb,bitrate=32000,cx=3,dtx=1", 150, ch=2, kind="pauses")
case("silk_voip", "mode=silk,bw=wb,bitrate=20000,cx=5", 100, app="voip")
case("silk_voip_48k", "mode=silk,bw=wb,bitrate=20000,cx=5", 60, rate=48000, app="voip")
case("silk_nopred", "mode=silk,bw=wb,bitrate=24000,cx=5,pred=1", 30)
case("silk_nopred_60ms_stereo", "mode=silk,bw=wb,bitrate=36000,cx=5,pred=1,us=60000", 12, ch=2)
case("silk_reset", "mode=silk,bw=wb,bitrate=20000,cx=5", 40, changes="20:reset=1")
# a new bandwidth: SILK's rate changes when the voice pauses, behind the transition filter
case("silk_bandwidths", "mode=silk,bitrate=20000,cx=2", 420, kind="pauses", changes="60:bitrate=7000|230:bitrate=20000")
case("silk_bandwidths_60ms", "mode=silk,bitrate=20000,cx=2,us=60000", 150, kind="pauses", changes="20:bitrate=7000|80:bitrate=20000")
case("silk_bandwidths_stereo", "mode=silk,bitrate=36000,cx=1,fc=2", 420, ch=2, kind="pauses", changes="60:bitrate=9000|230:bitrate=36000")
case("silk_maxbw", "mode=silk,bitrate=20000,cx=2,maxbw=mb", 40)
# hybrid
for bw in ("swb", "fb"):
    for us in (10000, 20000):
        for ch in (1, 2):
            case(f"hybrid_{bw}_{us // 1000}ms_{'mono' if ch == 1 else 'stereo'}", f"mode=silk,bw={bw},bitrate={28000 if ch == 1 else 44000},cx=5,us={us}", 40, rate=48000, ch=ch)
for c in (0, 1, 2, 3, 4, 7, 9):
    case(f"hybrid_c{c}", f"mode=silk,bw=fb,bitrate=32000,cx={c}", 30, rate=48000)
case("hybrid_cbr", "mode=silk,bw=fb,bitrate=32000,cx=5,vbr=0", 40, rate=48000)
case("hybrid_cbr_10ms_stereo", "mode=silk,bw=fb,bitrate=48000,cx=5,vbr=0,us=10000", 40, rate=48000, ch=2)
case("hybrid_vbr", "mode=silk,bw=fb,bitrate=32000,cx=5,cvbr=0", 40, rate=48000)
case("hybrid_low", "mode=silk,bw=fb,bitrate=16000,cx=5", 40, rate=48000)
case("hybrid_24k", "mode=silk,bw=swb,bitrate=26000,cx=5", 40, rate=24000)
case("hybrid_40ms", "mode=silk,bw=fb,bitrate=32000,cx=5,us=40000", 20, rate=48000)
case("hybrid_60ms_cbr", "mode=silk,bw=fb,bitrate=32000,cx=5,us=60000,vbr=0", 14, rate=48000)
case("hybrid_fec", "mode=silk,bw=fb,bitrate=36000,cx=5,fec=1,loss=15", 40, rate=48000)
case("hybrid_fec_stereo", "mode=silk,bw=fb,bitrate=56000,cx=5,fec=1,loss=15", 30, rate=48000, ch=2)
case("hybrid_dtx", "mode=silk,bw=fb,bitrate=32000,cx=3,dtx=1", 200, rate=48000, kind="pauses")
case("hybrid_voip_stereo", "mode=silk,bw=fb,bitrate=48000,cx=5", 40, rate=48000, ch=2, app="voip")
case("hybrid_nopred", "mode=silk,bw=fb,bitrate=36000,cx=5,pred=1", 30, rate=48000)
case("hybrid_tight", "mode=silk,bw=fb,bitrate=30000,cx=5,max=50", 40, rate=48000)
case("hybrid_stereo_mono", "mode=silk,bw=fb,bitrate=44000,cx=5", 50, rate=48000, ch=2, changes="15:bitrate=16000|35:bitrate=44000")
# from one mode to another, each way, with the redundant frames that belong to it
case("modes_silk_celt", "mode=silk,bw=wb,bitrate=24000,cx=5", 60, rate=48000, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_silk_celt_cbr", "mode=silk,bw=wb,bitrate=24000,cx=5,vbr=0", 60, rate=48000, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_silk_celt_60ms", "mode=silk,bw=wb,bitrate=24000,cx=5,us=60000", 24, rate=48000, changes="6:mode=celt|12:mode=silk|18:mode=celt")
case("modes_silk_celt_10ms", "mode=silk,bw=wb,bitrate=24000,cx=5,us=10000", 60, rate=48000, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_silk_celt_stereo", "mode=silk,bw=wb,bitrate=40000,cx=5", 60, rate=48000, ch=2, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_hybrid_celt", "mode=silk,bw=fb,bitrate=36000,cx=5", 60, rate=48000, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_hybrid_celt_cbr_stereo", "mode=silk,bw=fb,bitrate=48000,cx=5,vbr=0", 60, rate=48000, ch=2, changes="15:mode=celt|30:mode=silk|45:mode=celt")
case("modes_hybrid_celt_40ms", "mode=silk,bw=fb,bitrate=36000,cx=5,us=40000", 30, rate=48000, changes="8:mode=celt|16:mode=silk|24:mode=celt")
case("modes_silk_hybrid", "mode=silk,bw=wb,bitrate=28000,cx=5", 60, rate=48000, changes="15:bw=fb|30:bw=wb|45:bw=swb")
case("modes_short", "mode=silk,bw=wb,bitrate=32000,cx=5", 60, rate=48000, changes="15:us=5000|30:us=20000|45:us=2500")
case("modes_low_rate", "mode=silk,bw=wb,bitrate=12000,cx=5", 60, rate=48000, changes="15:mode=celt|30:mode=silk|45:mode=celt")
# libopus's own choice
case("auto_mono_rates", "bitrate=12000,cx=5", 200, rate=48000, kind="pauses", changes="40:bitrate=24000|80:bitrate=48000|120:bitrate=80000|160:bitrate=20000")
case("auto_stereo_rates", "bitrate=16000,cx=5", 200, rate=48000, ch=2, kind="pauses", changes="40:bitrate=32000|80:bitrate=48000|120:bitrate=96000|160:bitrate=24000")
case("auto_voip_stereo", "bitrate=50000,cx=5", 100, rate=48000, ch=2, app="voip", changes="25:bitrate=56000|50:bitrate=62000|75:bitrate=46000")
case("auto_voice_music", "bitrate=32000,cx=5,signal=voice", 80, rate=48000, changes="20:signal=music|40:signal=voice|60:signal=auto")
case("auto_fec", "bitrate=64000,cx=5,fec=1,loss=20,vbr=0", 60, rate=48000, ch=2, changes="20:fec=2|40:signal=music")
case("auto_dtx_voip", "bitrate=20000,cx=5,dtx=1", 200, rate=16000, app="voip", kind="pauses")
case("auto_defaults", "", 100, rate=48000, ch=2)
case("auto_too_small", "bitrate=5000,cx=5,us=10000", 60, rate=48000, changes="20:max=2|40:max=1500")

# complexity 10: the analysis says what the sound is, and CELT, the choice of the coder and of the bandwidth, and DTX go by it
def analysis(name, settings, packets, **more):
    case(f"analysis_{name}", f"cx=10,{settings}", packets, **more)


analysis("voice_16k", "bitrate=24000", 100)
analysis("voice_24k", "bitrate=24000", 80, rate=24000)
analysis("voice_48k_stereo", "bitrate=36000", 100, rate=48000, ch=2)
analysis("music", "bitrate=32000", 100, rate=48000, kind="music")
analysis("music_16k", "bitrate=24000", 80, kind="music")
analysis("music_24k", "bitrate=28000", 80, rate=24000, kind="music")
analysis("music_stereo", "bitrate=64000", 100, rate=48000, ch=2, kind="music")
analysis("music_low", "bitrate=14000", 80, rate=48000, kind="music")
analysis("turns", "bitrate=28000", 450, rate=48000, kind="turns")
analysis("turns_stereo", "bitrate=44000", 320, rate=48000, ch=2, kind="turns")
analysis("turns_60ms", "bitrate=28000,us=60000", 150, rate=48000, kind="turns")
analysis("signal", "bitrate=30000,signal=voice", 100, rate=48000, kind="turns", changes="25:signal=music|50:signal=auto|75:signal=voice")
analysis("celt_vbr", "mode=celt,bitrate=96000,cvbr=0", 80, rate=48000, ch=2, kind="music")
analysis("celt_cbr", "mode=celt,bitrate=64000,vbr=0", 80, rate=48000, kind="music")
analysis("celt_rates", "mode=celt,bitrate=16000", 100, rate=48000, kind="music", changes="20:bitrate=24000|40:bitrate=40000|60:bitrate=56000|80:bitrate=90000")
analysis("celt_voice", "mode=celt,bitrate=40000", 80, rate=48000)
analysis("celt_lowdelay", "bitrate=80000,us=10000", 150, rate=48000, ch=2, app="lowdelay", kind="music")
analysis("celt_durations", "mode=celt,bitrate=64000,us=2500", 120, rate=48000, kind="music", changes="30:us=5000|50:us=10000|70:us=20000|85:us=40000|95:us=60000|105:us=100000|113:us=2500")
analysis("durations", "bitrate=24000", 60, rate=48000, changes="10:us=10000|22:us=40000|30:us=120000|36:us=5000|44:us=80000|52:us=20000")
analysis("hybrid", "mode=silk,bw=fb,bitrate=34000", 60, rate=48000)
analysis("hybrid_stereo_cbr", "mode=silk,bw=fb,bitrate=48000,vbr=0", 50, rate=48000, ch=2)
analysis("fec", "bitrate=30000,fec=1,loss=12", 100, rate=48000, kind="turns")
analysis("dtx", "bitrate=24000,dtx=1", 200, rate=48000, kind="pauses")
analysis("dtx_hiss", "bitrate=24000,dtx=1", 200, kind="hiss")
analysis("dtx_celt", "mode=celt,bitrate=48000,dtx=1", 200, rate=48000, ch=2, kind="pauses")
analysis("dtx_celt_cbr_60ms", "mode=celt,bitrate=48000,dtx=1,vbr=0,us=60000", 70, rate=48000, kind="pauses")
analysis("dtx_silk_10ms", "mode=silk,bw=wb,bitrate=20000,dtx=1,us=10000", 400, kind="pauses")
analysis("reset", "bitrate=26000", 80, rate=48000, kind="turns", changes="40:reset=1")
analysis("onoff", "bitrate=26000", 90, rate=48000, kind="music", changes="30:cx=5|50:cx=10")
analysis("8k", "bitrate=12000", 40, rate=8000)
analysis("ahead", "bitrate=28000,us=1900000,dur=5004", 330, rate=48000, kind="turns")
analysis("ahead_stereo_60ms", "bitrate=44000,us=1000000,dur=5006", 110, rate=48000, ch=2, kind="turns")
analysis("ahead_celt", "mode=celt,bitrate=64000,us=120000,dur=5004", 60, rate=48000, ch=2, kind="music")
analysis("ahead_changing", "bitrate=28000,us=3000000,dur=5004", 120, rate=24000, kind="turns", changes="20:us=20000|60:us=300000|80:dur=5003|100:us=10000,dur=5000")


class Encoder:
    def __init__(self, dll):
        self.lib = ctypes.CDLL(dll)
        self.lib.opus_encoder_create.restype = ctypes.c_void_p
        self.lib.opus_encode.restype = ctypes.c_int
        self.lib.opus_get_version_string.restype = ctypes.c_char_p

    def ctl(self, enc, request, *args):
        r = self.lib.opus_encoder_ctl(ctypes.c_void_p(enc), ctypes.c_int(request), *args)
        if r != 0:
            raise RuntimeError(f"opus_encoder_ctl({request}) = {r}")

    def encode(self, c, sources):
        err = ctypes.c_int(0)
        enc = self.lib.opus_encoder_create(ctypes.c_int(c["rate"]), ctypes.c_int(c["ch"]), ctypes.c_int(APP[c["app"]]), ctypes.byref(err))
        if err.value != 0:
            raise RuntimeError(f"opus_encoder_create {err.value}")
        now = parse(DEFAULTS)
        changes = {int(p): parse(s) for p, s in (part.split(":") for part in c["changes"].split("|") if part)}
        wanted = {**now, **parse(c["settings"])}
        at, packets = 0, []
        for p in range(c["packets"]):
            wanted.update(changes.get(p, {}))
            if wanted.pop("reset", 0):
                self.ctl(enc, OPUS_RESET_STATE)
            for k, request in CTL.items():
                self.ctl(enc, request, ctypes.c_int(wanted[k]))
            n = c["rate"] * wanted["us"] // 1_000_000
            pcm = sound(sources, c["kind"], c["rate"], c["ch"], at, n)
            at += c["rate"] * DURATIONS.get(wanted["dur"], wanted["us"]) // 1_000_000
            out = ctypes.create_string_buffer(1500)
            size = self.lib.opus_encode(ctypes.c_void_p(enc), (ctypes.c_short * len(pcm))(*pcm), ctypes.c_int(n), out, ctypes.c_int(wanted["max"]))
            if size <= 0:
                raise RuntimeError(f"{c['name']} packet {p}: opus_encode {size}")
            rng = ctypes.c_uint32(0)
            self.ctl(enc, OPUS_GET_FINAL_RANGE, ctypes.byref(rng))
            packets.append((out.raw[:size], rng.value))
        self.lib.opus_encoder_destroy(ctypes.c_void_p(enc))
        return packets


def main():
    if len(sys.argv) not in (4, 5, 6):
        print(__doc__)
        sys.exit(2)
    opus = Encoder(sys.argv[1])
    with wave.open(sys.argv[2]) as w:
        assert (w.getframerate(), w.getnchannels(), w.getsampwidth()) == (16000, 1, 2)
        voice = array.array("h", w.readframes(64000))
    with open(sys.argv[3], "rb") as f:
        music = array.array("h", f.read(4 * 48000 * 2))
    sources = voice, music
    only = sys.argv[4] if len(sys.argv) > 4 else ""
    tap = sys.argv[5] if len(sys.argv) > 5 else None
    if tap:
        os.makedirs(tap, exist_ok=True)
    os.makedirs(OUT, exist_ok=True)
    lines = [f"# {opus.lib.opus_get_version_string().decode()}, fixed point, intrinsics off", "name\trate\tchannels\tapplication\tsound\tpackets\tsettings\tchanges"]
    total = 0
    for c in CASES:
        lines.append("\t".join(str(c[k]) for k in ("name", "rate", "ch", "app", "kind", "packets", "settings", "changes")))
        if not c["name"].startswith(only):
            continue
        if tap:
            opus.lib.opus_dbg_silk_open(os.path.join(tap, c["name"] + ".tap").encode())
            opus.encode(c, sources)
            opus.lib.opus_dbg_silk_open(None)
            continue
        packets = opus.encode(c, sources)
        with open(os.path.join(OUT, c["name"] + ".pkt"), "wb") as f:
            for data, rng in packets:
                f.write(struct.pack("<HI", len(data), rng) + data)
        modes = "".join("c" if d[0] >= 128 else "h" if d[0] >= 96 else "nmw"[d[0] >> 5] for d, _ in packets)
        runs, i = [], 0
        while i < len(modes):
            j = i
            while j < len(modes) and modes[j] == modes[i]:
                j += 1
            runs.append(f"{j - i}{modes[i]}")
            i = j
        size = sum(len(d) for d, _ in packets)
        total += size
        print(f"{c['name']}: {size} bytes, {sum(len(d) <= 2 for d, _ in packets)} empty, {' '.join(runs)}")
    if not only and not tap:
        with open(os.path.join(OUT, "voice16.s16"), "wb") as f:
            f.write(voice.tobytes())
        with open(os.path.join(OUT, "music48.s16"), "wb") as f:
            f.write(music.tobytes())
        with open(os.path.join(OUT, "cases.tsv"), "w", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
    print(len(CASES), "cases,", total, "bytes")


if __name__ == "__main__":
    main()

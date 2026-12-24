"""Fixtures for OpusMultistreamEncoderGpu: what LIBOPUS's multistream and projection encoders make of one input.

libopus is the 1.5.2 of make_opus_fixtures.py (FIXED POINT, intrinsics off). All streams are CELT (OPUS_SET_FORCE_MODE, or the application of low delay), but in the cases auto_ libopus chooses; the cases analysis_ are complexity 10.

input.pcm16.gz    8 columns of int16 samples, interleaved. Channel c of a case is column c % 8, from sample 1237 * (c // 8) on and round; every case starts at the first sample.
cases.tsv         name, samples a second, channels, layout ("family n", "projection", or "streams stereo mapping"), application, samples a packet, most bytes a packet, the settings
                  ("packet:setting=value", by the names of the C# properties; "packet:reset"; "stream1.setting" for one stream), OPUS_GET_FINAL_RANGE after each packet (hexadecimal, comma
                  list), the OpusHead that belongs to it (hexadecimal), notes
<name>.opusp      the packets, each a little-endian uint16 with its length and the bytes

Usage: python -I make_opus_multistream_encoder_fixtures.py <path to opus.dll>
"""
import ctypes
import gzip
import importlib.util
import math
import os
import random
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ms, signals = load("make_opus_multistream_fixtures"), load("make_opus_encoder_fixtures")
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "OpusMultistreamEnc"))
COLUMNS, TOTAL = 8, 19200
APPLICATIONS = {"Voip": 2048, "Audio": 2049, "RestrictedLowDelay": 2051}
CTL = {"Bitrate": 4002, "MaxBandwidth": 4004, "Vbr": 4006, "Bandwidth": 4008, "Complexity": 4010, "InbandFec": 4012, "Dtx": 4016, "PacketLossPercent": 4014, "VbrConstraint": 4020, "ForceChannels": 4022, "Signal": 4024,
       "LsbDepth": 4036, "PredictionDisabled": 4042, "PhaseInversionDisabled": 4046}
OPUS_GET_BITRATE, OPUS_GET_LOOKAHEAD, OPUS_RESET_STATE, GET_ENCODER_STATE, GET_MATRIX_GAIN = 4003, 4027, 4028, 5120, 6001


def columns():
    """Music, speech, other music, a quiet chord, the first column again (softer and a little later), low frequencies, silence with a few beats, noise that swells."""
    rng = random.Random(5)
    a, b, c = signals.music(48000, 1, TOTAL, 3), signals.speech(48000, 1, TOTAL, 4), signals.music(44100, 1, TOTAL, 9)
    quiet = [int(900 * math.sin(2 * math.pi * 523.25 * i / 48000) + 500 * math.sin(2 * math.pi * 6100 * i / 48000)) for i in range(TOTAL)]
    low = [int(9000 * math.sin(2 * math.pi * 55 * i / 48000) * (0.6 + 0.4 * math.sin(2 * math.pi * 4 * i / 48000))) for i in range(TOTAL)]
    beats = [int(24000 * math.exp(-(i % 5400) / 160) * math.sin(i % 5400 / 3)) if i > 7000 else 0 for i in range(TOTAL)]
    noise = [int(rng.gauss(0, 1) * 5000 * i / TOTAL) for i in range(TOTAL)]
    return [a, b, c, quiet, [a[max(0, i - 31)] * 5 // 8 for i in range(TOTAL)], low, beats, noise]


# name, samples a second, channels, layout, application, microseconds a packet, packets, most bytes a packet, settings, notes
CASES = [
    ("surround_5.1", 48000, 6, "family 1", "Audio", 20000, 20, 7662, "0:Bitrate=256000", "5.1 at the settings libopus starts with: constrained VBR, complexity 9"),
    ("surround_7.1_vbr", 48000, 8, "family 1", "Audio", 20000, 16, 7662, "0:Bitrate=450000 0:VbrConstraint=0 0:Complexity=8", "7.1, unconstrained VBR"),
    ("surround_3_cbr_10ms", 48000, 3, "family 1", "Audio", 10000, 24, 7662, "0:Bitrate=120000 0:Vbr=0 0:Complexity=5", "three channels in front, constant rate"),
    ("surround_quad_60ms", 48000, 4, "family 1", "Audio", 60000, 6, 7662, "0:Bitrate=128000 0:Complexity=7", "four channels, three frames a packet: the mask is that of the loudest 20 ms"),
    ("surround_5_24k", 24000, 5, "family 1", "Voip", 20000, 24, 7662, "0:Bitrate=140000", "24 kHz input, VOIP: the high-pass of each stream"),
    ("surround_6.1_2.5ms_low_delay", 48000, 7, "family 1", "RestrictedLowDelay", 2500, 40, 7662, "0:Bitrate=700000 0:Complexity=6", "6.1 in packets of 2.5 ms"),
    ("surround_5.1_auto_rate", 48000, 6, "family 1", "Audio", 20000, 8, 7662, "", "no bitrate set: libopus codes surround sound narrowband"),
    ("surround_5.1_cbr_40ms", 48000, 6, "family 1", "Audio", 40000, 8, 7662, "0:Bitrate=200000 0:Vbr=0", "two frames a packet at a constant rate: the last stream fills the packet"),
    ("surround_5.1_cbr_100ms", 48000, 6, "family 1", "Audio", 100000, 3, 7662, "0:Bitrate=180000 0:Vbr=0 0:Complexity=3", "100 ms: another byte for each stream"),
    ("surround_5.1_tight", 48000, 6, "family 1", "Audio", 20000, 16, 640, "0:Bitrate=400000 0:VbrConstraint=0", "VBR against a limit of 640 bytes: what a stream may have depends on those before it"),
    ("surround_5.1_tight_120ms", 48000, 6, "family 1", "Audio", 120000, 3, 2400, "0:Bitrate=256000 0:VbrConstraint=0", "six frames a packet against a limit of 2400 bytes"),
    ("surround_5.1_most", 48000, 6, "family 1", "Audio", 20000, 6, 20000, "0:Bitrate=1800000 0:Complexity=4", "300 kb/s a channel: the streams' own limit"),
    ("surround_5.1_starved", 48000, 6, "family 1", "Audio", 10000, 12, 7662, "0:Bitrate=9000 0:Vbr=0", "too few bytes for the streams: packets without a frame"),
    ("surround_7.1_rates", 48000, 8, "family 1", "Audio", 20000, 20, 7662, "0:Bitrate=90000 5:Bitrate=52000 10:Bitrate=36000 15:Bitrate=300000 15:Complexity=2",
     "the bandwidth by the bitrate: fullband, wideband, narrowband, and back"),
    ("surround_5.1_8k", 8000, 6, "family 1", "Audio", 20000, 24, 7662, "0:Bitrate=100000", "8 kHz input"),
    ("surround_4_16k_low_rate", 16000, 4, "family 1", "Audio", 20000, 24, 7662, "0:Bitrate=44000 0:VbrConstraint=0 0:Signal=3001", "16 kHz input at a low rate"),
    ("surround_5.1_options", 48000, 6, "family 1", "Audio", 20000, 16, 7662,
     "0:Bitrate=220000 0:PacketLossPercent=20 0:PhaseInversionDisabled=1 0:LsbDepth=12 4:PredictionDisabled=1 8:PredictionDisabled=0 10:reset", "loss, prediction, phase inversion, depth, a reset"),
    ("ambisonics_4", 48000, 4, "family 2", "Audio", 20000, 14, 7662, "0:Bitrate=192000", "the first order, a mono stream for each channel"),
    ("ambisonics_11_auto_rate", 48000, 11, "family 2", "Audio", 20000, 6, 15000, "0:VbrConstraint=0", "the second order and a stereo pair, which is the first stream"),
    ("separate_3", 48000, 3, "family 255", "Audio", 20000, 14, 7662, "0:Bitrate=150000 0:MaxBandwidth=1104 3:stream1.Complexity=1", "three channels that have nothing to do with each other"),
    ("mapping_shared_and_silent", 48000, 6, "3 1 3,0,255,1,2,0", "Audio", 20000, 12, 7662, "0:Bitrate=160000 0:VbrConstraint=0",
     "a layout of its own: one channel is not coded, two are the same one (the first counts)"),
    ("stereo_streams_forced_mono", 48000, 4, "2 2 0,1,2,3", "Audio", 10000, 16, 7662, "0:Bitrate=64000 0:ForceChannels=1 8:ForceChannels=2", "two stereo streams coded in mono, then in stereo"),
    ("one_stream_stereo", 48000, 2, "family 1", "Audio", 20000, 12, 1500, "0:Bitrate=96000", "stereo: one stream, no surround sound"),
    ("one_stream_mono_over_the_limit", 48000, 1, "family 0", "Audio", 20000, 6, 4000, "0:Bitrate=510000 0:Vbr=0", "libopus takes 300 kb/s at most for a channel"),
    ("one_stream_mono_variable_over_the_limit", 48000, 1, "family 0", "Audio", 20000, 10, 4000, "0:Bitrate=300000", "and CELT 260 at a variable rate"),
    ("projection_4", 48000, 4, "projection", "Audio", 20000, 14, 7662, "0:Bitrate=160000", "the first order through a matrix: two stereo streams"),
    ("projection_11_cbr", 48000, 11, "projection", "Audio", 20000, 6, 15000, "0:Bitrate=420000 0:Vbr=0", "the second order and a stereo pair through a matrix, constant rate"),
    ("projection_38_auto_rate", 24000, 38, "projection", "Audio", 20000, 2, 60000, "0:Complexity=1", "the fifth order and a stereo pair: 19 streams"),
    ("analysis_surround_5.1", 48000, 6, "family 1", "Audio", 20000, 20, 7662, "0:Bitrate=200000 0:Complexity=10", "every stream has an analysis of its own"),
    ("analysis_surround_7.1_60ms", 48000, 8, "family 1", "Audio", 60000, 6, 7662, "0:Bitrate=300000 0:Complexity=10 0:VbrConstraint=0", "three frames a packet"),
    ("analysis_ambisonics_4", 48000, 4, "family 2", "Audio", 20000, 20, 7662, "0:Bitrate=160000 0:Complexity=10", "mono streams"),
    ("analysis_projection_4", 48000, 4, "projection", "Audio", 20000, 20, 7662, "0:Bitrate=160000 0:Complexity=10", "the analysis hears the input as it is before the matrix"),
    ("analysis_projection_11", 48000, 11, "projection", "Audio", 20000, 12, 15000, "0:Bitrate=420000 0:Complexity=10 0:Vbr=0", "the same with a mono stream: 11 channels are 5 pairs and one"),
    ("auto_surround_5.1_voip", 48000, 6, "family 1", "Voip", 20000, 20, 7662, "0:Bitrate=90000", "the centre is hybrid, its rate by the mask; the pairs and the low frequencies stay CELT"),
    ("auto_surround_5.1_low", 48000, 6, "family 1", "Voip", 20000, 20, 7662, "0:Bitrate=40000 0:Complexity=5", "wideband: the centre is SILK"),
    ("auto_surround_3_60ms_cbr", 48000, 3, "family 1", "Voip", 60000, 6, 7662, "0:Bitrate=60000 0:Vbr=0", "three frames a packet at a constant rate"),
    ("auto_surround_5.1_fec", 48000, 6, "family 1", "Voip", 20000, 20, 7662, "0:Bitrate=100000 0:InbandFec=1 0:PacketLossPercent=20 0:VbrConstraint=0", "redundant frames"),
    ("auto_surround_5.1_changes", 48000, 6, "family 1", "Voip", 20000, 20, 7662, "0:Bitrate=80000 6:Bitrate=420000 13:Bitrate=80000", "the centre goes to CELT and back"),
    ("auto_analysis_surround_5.1", 48000, 6, "family 1", "Audio", 20000, 20, 7662, "0:Bitrate=90000 0:Complexity=10", "the analysis tells speech from music"),
    ("auto_separate_3", 48000, 3, "family 255", "Audio", 20000, 20, 7662, "0:Bitrate=36000 10:Bitrate=24000", "12 and 8 kb/s a stream"),
    ("auto_separate_8_dtx", 16000, 8, "family 255", "Voip", 20000, 50, 7662, "0:Bitrate=120000 0:Dtx=1", "one of them is silent for most of the time: its packets say nothing"),
    ("auto_pairs", 48000, 4, "2 2 0,1,2,3", "Voip", 20000, 20, 7662, "0:Bitrate=80000 8:Bitrate=140000 14:Bitrate=50000", "two stereo streams, the coder by their width"),
    ("auto_ambisonics_4", 48000, 4, "family 2", "Voip", 20000, 10, 7662, "0:Bitrate=64000", "ambisonics stay CELT"),
    ("auto_projection_4", 48000, 4, "projection", "Audio", 20000, 20, 7662, "0:Bitrate=22000", "but not those with a matrix: libopus lets their streams choose"),
    ("auto_one_stream", 48000, 1, "family 0", "Voip", 40000, 10, 4000, "0:Bitrate=24000", "one mono stream"),
]


def tocs(packet, streams):
    """The first byte of every stream's packet and how many bytes its frames have; all but the last are self-delimited (RFC 6716, appendix B)."""
    at, found = 0, []

    def length():
        nonlocal at
        n = packet[at]
        at += 1
        if n >= 252:
            n += 4 * packet[at]
            at += 1
        return n

    for s in range(streams):
        toc = packet[at]
        if s == streams - 1:
            found.append((toc, len(packet) - at - 1))
            break
        at += 1
        code = toc & 3
        if code == 0:
            total = length()
        elif code == 1:
            total = 2 * length()
        elif code == 2:
            total = length()
            total += length()
        else:
            info, padding = packet[at], 0
            at += 1
            if info & 64:
                while packet[at] == 255:
                    padding += 254
                    at += 1
                padding += packet[at]
                at += 1
            frames = info & 63
            total = sum(length() for _ in range(frames)) if info & 128 else frames * length()
            total += padding
        found.append((toc, total))
        at += total
    return found


def main():
    if len(sys.argv) != 2:
        print(__doc__)
        sys.exit(2)
    opus = ms.Multistream(sys.argv[1])
    ip = ctypes.POINTER(ctypes.c_int)
    os.makedirs(OUT, exist_ok=True)
    table = columns()
    raw = struct.pack(f"<{COLUMNS * TOTAL}h", *(table[c][i] for i in range(TOTAL) for c in range(COLUMNS)))
    with open(os.path.join(OUT, "input.pcm16.gz"), "wb") as f:
        f.write(gzip.compress(raw, 9, mtime=0))
    rows = [f"# {opus.lib.opus_get_version_string().decode()}, fixed point, intrinsics off"]
    total = 0
    for name, rate, channels, layout, application, us, packets, most, settings, notes in CASES:
        frame = rate * us // 1_000_000
        assert frame * packets <= TOTAL, name
        streams, coupled, err, mapping = ctypes.c_int(0), ctypes.c_int(0), ctypes.c_int(0), (ctypes.c_ubyte * 255)()
        family = "multistream"
        if layout == "projection":
            family = ms.PROJECTION
            enc = opus.lib.opus_projection_ambisonics_encoder_create(rate, channels, 3, ctypes.byref(streams), ctypes.byref(coupled), APPLICATIONS[application], ctypes.byref(err))
        elif layout.startswith("family"):
            enc = opus.lib.opus_multistream_surround_encoder_create(rate, channels, int(layout[7:]), ctypes.byref(streams), ctypes.byref(coupled), mapping, APPLICATIONS[application],
                                                                   ctypes.byref(err))
        else:
            streams.value, coupled.value, numbers = (int(layout.split()[0]), int(layout.split()[1]), [int(v) for v in layout.split()[2].split(",")])
            mapping = (ctypes.c_ubyte * 255)(*numbers)
            enc = opus.lib.opus_multistream_encoder_create(rate, channels, streams.value, coupled.value, mapping, APPLICATIONS[application], ctypes.byref(err))
        assert err.value == 0, (name, err.value)

        def ctl(request, value, stream=None):
            if stream is None:
                opus.ms_ctl("encoder", enc, request, value, family)
                return
            one = ctypes.c_void_p(0)
            r = getattr(opus.lib, f"opus_{family}_encoder_ctl")(ctypes.c_void_p(enc), ctypes.c_int(GET_ENCODER_STATE), ctypes.c_int(stream), ctypes.byref(one))
            assert r == 0, (name, r)
            r = opus.lib.opus_encoder_ctl(one, ctypes.c_int(request), value)
            assert r == 0, (name, r)

        if application != "RestrictedLowDelay" and not name.startswith("auto_"):
            ctl(11002, ctypes.c_int(1002))
        lookahead, gain = ctypes.c_int(0), ctypes.c_int(0)
        ctl(OPUS_GET_LOOKAHEAD, ctypes.byref(lookahead))
        number = 3 if family == ms.PROJECTION else int(layout[7:]) if layout.startswith("family") else 255
        behind = b""
        if family == ms.PROJECTION:
            ctl(GET_MATRIX_GAIN, ctypes.byref(gain))
            matrix = ctypes.create_string_buffer(2 * channels * (streams.value + coupled.value))
            r = opus.lib.opus_projection_encoder_ctl(ctypes.c_void_p(enc), ctypes.c_int(ms.GET_MATRIX), matrix, ctypes.c_int(len(matrix)))
            assert r == 0, (name, r)
            behind = matrix.raw
        else:
            behind = bytes(mapping[:channels])
        head = b"OpusHead" + struct.pack("<BBHIhB", 1, channels, lookahead.value * (48000 // rate), rate, gain.value, number)
        if number != 0:
            head += bytes([streams.value, coupled.value]) + behind

        changes = {}
        for s in settings.split():
            at, what = s.split(":")
            changes.setdefault(int(at), []).append(what)
        stream, ranges, sizes, coders = b"", [], [], [""] * streams.value
        for p in range(packets):
            for what in changes.get(p, []):
                if what == "reset":
                    r = getattr(opus.lib, f"opus_{family}_encoder_ctl")(ctypes.c_void_p(enc), ctypes.c_int(OPUS_RESET_STATE))
                    assert r == 0, (name, r)
                    continue
                key, value = what.split("=")
                one = None
                if key.startswith("stream"):
                    one, key = int(key[6:key.index(".")]), key[key.index(".") + 1:]
                ctl(CTL[key], ctypes.c_int(int(value)), one)
            part = [table[c % COLUMNS][(i + 1237 * (c // COLUMNS)) % TOTAL] for i in range(p * frame, (p + 1) * frame) for c in range(channels)]
            out = ctypes.create_string_buffer(most)
            n = getattr(opus.lib, f"opus_{family}_encode")(enc, (ctypes.c_short * len(part))(*part), frame, out, most)
            assert n > 0, (name, p, n)
            final = ctypes.c_uint32(0)
            ctl(signals.OPUS_GET_FINAL_RANGE, ctypes.byref(final))
            stream += struct.pack("<H", n) + out.raw[:n]
            ranges.append(final.value)
            for s, (toc, size) in enumerate(tocs(out.raw[:n], streams.value)):
                coders[s] += "-" if size == 0 else "S" if toc < 96 else "H" if toc < 128 else "C"
            sizes.append(n)
        with open(os.path.join(OUT, name + ".opusp"), "wb") as f:
            f.write(stream)
        total += len(stream)
        rows.append("\t".join([name, str(rate), str(channels), layout, application, str(frame), str(most), settings or "-", ",".join(f"{r:X}" for r in ranges), head.hex(), notes]))
        print(f"{name}: {streams.value} streams ({coupled.value} stereo), {min(sizes)} to {max(sizes)} B a packet of at most {most}, first TOC {stream[2]:02X}" + (", coders " + " ".join(coders) if name.startswith("auto_") else ""))
    with open(os.path.join(OUT, "cases.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")
    print(len(CASES), "cases,", total, "B of packets, input", os.path.getsize(os.path.join(OUT, "input.pcm16.gz")), "B")


if __name__ == "__main__":
    main()

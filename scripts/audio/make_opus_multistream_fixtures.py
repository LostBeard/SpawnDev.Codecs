"""Fixtures for OpusMultistreamDecoderGpu and for OpusDecoderGpu's options (output gain, in-band FEC, phase inversion, reset): packets of LIBOPUS's multistream encoder and what
its multistream decoder makes of them.

libopus is the 1.5.2 of make_opus_fixtures.py (FIXED POINT, intrinsics off), which has the class that calls it and the signals.

cases.tsv         name, samples a second, channels, streams, stereo streams, channel mapping (comma list; "matrix " and the demixing matrix for the projection coders), gain (1/256 dB), packet duration in microseconds, the decoder's
                  OPUS_GET_FINAL_RANGE after each output (hexadecimal, comma list; 0 for a concealed one), OPUS_GET_PITCH after each output (comma list; - for more than one
                  stream), OPUS_SET_PHASE_INVERSION_DISABLED (- if it is not set), opus_packet_has_lbrr of each packet that arrives (one digit each; - for more than
                  one stream), notes
<name>.opusp      records, each a little-endian uint16 and what it says: a length and the bytes of a packet; 0xFFFF: a lost packet; 0xFFFE and a uint16 n: n times 2.5 ms are lost and
                  decoded with decode_fec from the packet that comes next; 0xFFFD: the decoder is reset (no output)
<name>.pcm16.gz   the interleaved int16 samples of opus_multistream_decode, packet after packet

Usage: python -I make_opus_multistream_fixtures.py <path to opus.dll>
"""
import ctypes
import gzip
import importlib.util
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("make_opus_fixtures", os.path.join(HERE, "make_opus_fixtures.py"))
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
OUT = os.path.normpath(os.path.join(HERE, "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "OpusMultistream"))
VOIP, AUDIO, OPUS_SET_GAIN = 2048, 2049, 4034
PROJECTION, GET_MATRIX_SIZE, GET_MATRIX = "projection", 6003, 6005
OPUS_RESET_STATE, OPUS_GET_PITCH, OPUS_SET_PHASE_INVERSION_DISABLED, OPUS_MULTISTREAM_GET_DECODER_STATE = 4028, 4033, 4046, 5122
ubytes = ctypes.POINTER(ctypes.c_ubyte)


class Multistream(base.Opus):
    def __init__(self, dll):
        super().__init__(dll)
        l, i, p = self.lib, ctypes.c_int, ctypes.c_void_p
        ip = ctypes.POINTER(i)
        l.opus_multistream_surround_encoder_create.restype = p
        l.opus_multistream_surround_encoder_create.argtypes = [i, i, i, ip, ip, ubytes, i, ip]
        l.opus_multistream_encoder_create.restype = p
        l.opus_multistream_encoder_create.argtypes = [i, i, i, i, ubytes, i, ip]
        l.opus_multistream_decoder_create.restype = p
        l.opus_multistream_decoder_create.argtypes = [i, i, i, i, ubytes, ip]
        l.opus_projection_ambisonics_encoder_create.restype = p
        l.opus_projection_ambisonics_encoder_create.argtypes = [i, i, i, ip, ip, i, ip]
        l.opus_projection_decoder_create.restype = p
        l.opus_projection_decoder_create.argtypes = [i, i, i, i, ctypes.c_char_p, i, ip]
        for family in "multistream", PROJECTION:
            getattr(l, f"opus_{family}_encode").argtypes = [p, ctypes.POINTER(ctypes.c_short), i, ctypes.c_char_p, i]
            getattr(l, f"opus_{family}_decode").argtypes = [p, ctypes.c_char_p, i, ctypes.POINTER(ctypes.c_short), i, i]
        l.opus_projection_decode_float.argtypes = [p, ctypes.c_char_p, i, ctypes.POINTER(ctypes.c_float), i, i]

    def ms_ctl(self, coder, state, request, value, family="multistream"):
        r = getattr(self.lib, f"opus_{family}_{coder}_ctl")(ctypes.c_void_p(state), ctypes.c_int(request), value)
        if r != 0:
            raise RuntimeError(f"{coder} ctl({request}) = {r}")

    def pitch(self, decoder):
        """OPUS_GET_PITCH of the first stream: the multistream decoder does not take it."""
        one, value = ctypes.c_void_p(0), ctypes.c_int(0)
        r = self.lib.opus_multistream_decoder_ctl(ctypes.c_void_p(decoder), ctypes.c_int(OPUS_MULTISTREAM_GET_DECODER_STATE), ctypes.c_int(0), ctypes.byref(one))
        assert r == 0, r
        r = self.lib.opus_decoder_ctl(one, ctypes.c_int(OPUS_GET_PITCH), ctypes.byref(value))
        assert r == 0, r
        return value.value


# name, signal, samples a second (encoder), channels, microseconds, packets, application, encoder's layout (a mapping family, or streams, stereo streams, mapping), settings,
# samples a second (decoder), decoder's mapping (None: the encoder's), gain, lost packets, notes
CASES = [
    ("surround_5.1_celt_loss", "music", 48000, 6, 20000, 12, AUDIO, 1, {base.OPUS_SET_BITRATE: 320000}, 48000, None, 0, {5, 9},
     "family 1, 5.1: two stereo and two mono streams, one of them of low frequencies only; losses"),
    ("surround_7.1_low_rate", "speech", 48000, 8, 20000, 12, VOIP, 1, {base.OPUS_SET_BITRATE: 130000}, 48000, None, 0, set(),
     "family 1, 7.1 at a low rate: a hybrid stream (the centre) beside those of CELT"),
    ("separate_3_silk_60ms", "speech", 16000, 3, 60000, 5, VOIP, (3, 0, [0, 1, 2]), {base.OPUS_SET_BITRATE: 60000, base.OPUS_SET_BANDWIDTH: 1103}, 16000, None, 0, {3},
     "three mono streams of SILK, 60 ms a packet"),
    ("separate_3_celt_60ms_cbr", "music", 48000, 3, 60000, 4, AUDIO, (2, 1, [0, 1, 2]), {base.OPUS_SET_BITRATE: 192000, base.OPUS_SET_VBR: 0}, 48000, None, 0, set(),
     "a stereo and a mono stream, CELT frames of 20 ms three to a packet, constant rate: self-delimited packets with a count byte"),
    ("mapping_twice_and_silent", "music", 24000, 3, 20000, 8, AUDIO, (2, 1, [0, 1, 2]), {base.OPUS_SET_BITRATE: 128000}, 24000, [2, 255, 1, 0, 1], 0, {4},
     "five output channels of three decoded ones: one of them twice, one silent"),
    ("gain_up_clips", "music", 48000, 3, 20000, 6, AUDIO, (2, 1, [0, 1, 2]), {base.OPUS_SET_BITRATE: 128000}, 48000, None, 3500, {3},
     "a gain of 13.7 dB: samples past full scale"),
    ("gain_down_mode_switches", "speech", 48000, 1, 20000, 24, VOIP, (1, 0, [0]), {base.OPUS_SET_BITRATE: 32000}, 48000, None, -1801, {14},
     "one mono stream that goes SILK, CELT, hybrid (transitions, redundant frames) with a gain of -7 dB"),
]


def opposed(rate, channels, samples, seed):
    """Stereo whose sides are nearly each other's negative: CELT codes such bands with an inverted phase."""
    left = base.music(rate, 1, samples, seed)
    noise = base.music(rate, 1, samples, seed + 1)
    out = []
    for a, b in zip(left, noise):
        out += [a, max(-32768, min(32767, (-15 * a + b) // 16))]
    return out


def half(rate, channels, samples, seed):
    return [v // 2 for v in base.music(rate, channels, samples, seed)]


def swinging(rate, channels, samples, seed):
    """Speech in stereo by turns the same on both sides (no side channel), opposed (hardly a middle channel) and on the left alone."""
    voice = base.speech(rate, 1, samples, seed, quiet=(2, 2))
    out = []
    for i, v in enumerate(voice):
        out += [v, (v, -v, v, -v, 0, v)[6 * i // samples]]
    return out


def fec(mode, bitrate, bandwidth, channels=-1000):
    return {base.OPUS_SET_INBAND_FEC: 1, base.OPUS_SET_PACKET_LOSS_PERC: 25, base.OPUS_SET_FORCE_MODE: mode, base.OPUS_SET_BITRATE: bitrate, base.OPUS_SET_BANDWIDTH: base.BW[bandwidth],
            base.OPUS_SET_FORCE_CHANNELS: channels}   # -1000: OPUS_AUTO


SILK, HYBRID, CELT = base.MODE_SILK_ONLY, base.MODE_HYBRID, base.MODE_CELT_ONLY
# As above, with what happens to the packets: "lost" says what becomes of a packet that does not arrive (0: concealed; n > 0: this packet and the n - 1 before it come from the
# one after it, which arrives; None: a later n takes care of it), "reset" before which packets the decoder is reset, "each" the settings of the encoder from a packet on, "fresh"
# that a new encoder takes over there (one encoder changes its rate only in a pause), "phase" the decoder's OPUS_SET_PHASE_INVERSION_DISABLED, "coupled" the decoder's stereo
# streams if they are not the encoder's.
MORE = [
    ("fec_silk_wb20_mono", "speech", 16000, 1, 20000, 30, VOIP, (1, 0, [0]), fec(SILK, 26000, "WB"), 48000, None, 0,
     {"lost": {5: 1, 11: None, 12: 2, 20: 0, 21: 1, 25: 1}}, "SILK of 20 ms with FEC: single losses, and two in a row from one copy, the first of them concealed"),
    ("fec_silk_wb60_stereo", "speech", 16000, 2, 60000, 12, VOIP, (1, 1, [0, 1]), fec(SILK, 44000, "WB"), 24000, None, 0,
     {"lost": {2: 1, 4: 1, 6: 1, 9: 1}}, "SILK of 60 ms in stereo: three frames a channel, some with a copy, some without, mid channel alone"),
    ("fec_silk_40ms_one_channel", "swinging", 16000, 2, 40000, 24, VOIP, (1, 1, [0, 1]), fec(SILK, 48000, "WB", 2), 16000, None, 0,
     {"lost": {2: 1, 4: 1, 6: 1, 8: 1, 10: 1, 12: 1, 15: 1, 18: 1, 20: 1, 22: 1}}, "a side channel that comes and goes: copies of the middle or the side channel alone"),
    ("fec_silk_40ms_channel_switches", "speech", 16000, 2, 40000, 20, VOIP, (1, 1, [0, 1]), fec(SILK, 40000, "WB"), 48000, None, 0,
     {"lost": {3: 1, 8: 1, 12: 1, 15: 1},
      "each": {p: {base.OPUS_SET_FORCE_CHANNELS: 2 - p // 4 % 2} for p in range(0, 20, 4)}}, "stereo and mono in turn, the last packet before a change or the first after it lost"),
    ("fec_silk_rate_switches", "speech", 48000, 2, 20000, 28, VOIP, (1, 1, [0, 1]), fec(SILK, 40000, "NB"), 16000, None, 0,
     {"lost": {3: 1, 8: 1, 11: 1, 16: 1, 19: 1, 24: 1}, "fresh": True,
      "each": {4 * k: {base.OPUS_SET_BANDWIDTH: base.BW[b]} for k, b in enumerate(("NB", "WB", "NB", "MB", "WB", "MB", "NB"))}},
     "8, 12 and 16 kHz inside, the last packet before a change or the first after it lost"),
    ("fec_hybrid_fb20_stereo", "speech", 48000, 2, 20000, 20, VOIP, (1, 1, [0, 1]), fec(HYBRID, 64000, "FB"), 48000, None, 0,
     {"lost": {4: 1, 9: 1, 11: 1, 14: None, 15: None, 16: 3}}, "hybrid: the copy has the low band, the upper one is concealed"),
    ("fec_mode_switches", "speech", 48000, 1, 20000, 40, VOIP, (1, 0, [0]), fec(SILK, 36000, "WB"), 24000, None, 0,
     {"lost": {3 * k - (k in (1, 3, 5, 8, 10, 12)): 1 for k in range(1, 13)},
      "each": {3 * k: {base.OPUS_SET_BANDWIDTH: 1103 if m == SILK else 1105, base.OPUS_SET_FORCE_MODE: m}
               for k, m in enumerate((SILK, CELT, HYBRID, SILK, HYBRID, CELT, SILK, CELT, HYBRID, SILK, HYBRID, CELT, SILK))}},
     "SILK, CELT and hybrid in turn, every change twice: with the last packet before it lost, and with the first after it; CELT has no copy"),
    ("fec_three_channels", "speech", 16000, 3, 20000, 16, VOIP, (2, 1, [0, 1, 2]), fec(SILK, 72000, "WB"), 16000, None, 0, {"lost": {4: 1, 9: None, 10: 2, 12: 0}},
     "a stereo and a mono stream, both with FEC"),
    ("fec_first_packet_and_reset", "speech", 16000, 1, 20000, 20, VOIP, (1, 0, [0]), fec(SILK, 26000, "WB"), 48000, None, 0,
     {"lost": {0: 0, 1: 1, 9: 0, 10: 0, 11: 1}, "reset": {10, 15}}, "the first packets are lost, of a new decoder and of one that was reset; a reset in the middle of the sound"),
    ("phase_inversion_off_stereo", "opposed", 48000, 2, 20000, 8, AUDIO, (1, 1, [0, 1]), {base.OPUS_SET_FORCE_MODE: CELT, base.OPUS_SET_BITRATE: 40000}, 48000, None, 0,
     {"phase": 1}, "CELT bands with an inverted phase, which the decoder is told to leave out"),
    ("phase_inversion_on_mono", "opposed", 48000, 2, 20000, 8, AUDIO, (1, 1, [0, 1]), {base.OPUS_SET_FORCE_MODE: CELT, base.OPUS_SET_BITRATE: 40000}, 48000, [0], 0,
     {"phase": 0, "coupled": 0}, "the same for a mono decoder, which leaves them out unless it is told not to"),
    ("reset_celt_and_hybrid", "music", 48000, 2, 20000, 16, AUDIO, (1, 1, [0, 1]), {base.OPUS_SET_FORCE_MODE: CELT, base.OPUS_SET_BITRATE: 96000}, 48000, None, 0,
     {"reset": {5, 11}, "lost": {6: 0}, "each": {8: {base.OPUS_SET_FORCE_MODE: HYBRID}}}, "a decoder that is reset in CELT and in hybrid frames, then goes on"),
    ("reset_silk_10ms_after_celt", "speech", 16000, 1, 10000, 40, VOIP, (1, 0, [0]), {base.OPUS_SET_FORCE_MODE: SILK, base.OPUS_SET_BITRATE: 30000, base.OPUS_SET_BANDWIDTH: 1103}, 48000, None, 0,
     {"lost": {18: 0, 22: 0, 23: 0, 36: 0},
      "each": {8: {base.OPUS_SET_FORCE_MODE: CELT}, 14: {base.OPUS_SET_FORCE_MODE: SILK, base.OPUS_SET_BANDWIDTH: 1101},
               26: {base.OPUS_SET_FORCE_MODE: CELT}, 32: {base.OPUS_SET_FORCE_MODE: SILK, base.OPUS_SET_BANDWIDTH: 1102}}},
     "SILK starts again after CELT with frames shorter than the excitation that concealment draws from: the rest of it is silence, not what was there before"),
    ("projection_4_channels", "speech", 16000, 4, 20000, 10, VOIP, PROJECTION, fec(SILK, 96000, "WB"), 48000, None, 0, {"lost": {4: 1, 7: 0}},
     "ambisonics of the first order through a matrix, two stereo streams, a loss with a copy and one without"),
    ("projection_11_channels", "half", 48000, 11, 20000, 5, AUDIO, PROJECTION, {base.OPUS_SET_BITRATE: 500000}, 48000, None, 0, {},
     "ambisonics of the second order and a stereo pair beside it through a matrix: five stereo streams and a mono one"),
]


def main():
    opus = Multistream(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    rows = [f"# {opus.lib.opus_get_version_string().decode()}, fixed point, intrinsics off"]
    for name, kind, rate, channels, us, packets, application, layout, settings, out_rate, out_mapping, gain, events, notes in CASES + MORE:
        if isinstance(events, set):
            events = {"lost": {p: 0 for p in events}}
        lost, phase = events.get("lost", {}), events.get("phase")
        frame, err = rate * us // 1_000_000, ctypes.c_int(0)
        mapping = (ctypes.c_ubyte * 255)()
        streams, coupled = ctypes.c_int(0), ctypes.c_int(0)
        family = PROJECTION if layout == PROJECTION else "multistream"
        encode, decode = getattr(opus.lib, f"opus_{family}_encode"), getattr(opus.lib, f"opus_{family}_decode")
        if family == PROJECTION:
            enc = opus.lib.opus_projection_ambisonics_encoder_create(rate, channels, 3, ctypes.byref(streams), ctypes.byref(coupled), application, ctypes.byref(err))
            streams, coupled = streams.value, coupled.value
        elif isinstance(layout, int):
            enc = opus.lib.opus_multistream_surround_encoder_create(rate, channels, layout, ctypes.byref(streams), ctypes.byref(coupled), mapping, application, ctypes.byref(err))
            streams, coupled = streams.value, coupled.value
        else:
            streams, coupled = layout[:2]
            for c, m in enumerate(layout[2]):
                mapping[c] = m
            enc = opus.lib.opus_multistream_encoder_create(rate, channels, streams, coupled, mapping, application, ctypes.byref(err))
        assert err.value == 0, (name, err.value)
        for k, v in settings.items():
            opus.ms_ctl("encoder", enc, k, ctypes.c_int(v), family)
        encoder_layout = (rate, channels, streams, coupled, mapping, application)
        table = out_mapping or list(mapping[:channels])
        coupled = events.get("coupled", coupled)
        if family == PROJECTION:
            size = ctypes.c_int(0)
            opus.ms_ctl("encoder", enc, GET_MATRIX_SIZE, ctypes.byref(size), family)
            matrix = ctypes.create_string_buffer(size.value)
            r = opus.lib.opus_projection_encoder_ctl(ctypes.c_void_p(enc), ctypes.c_int(GET_MATRIX), matrix, size)
            assert r == 0 and size.value == 2 * channels * (streams + coupled), (name, r, size.value)
            dec, exact = (opus.lib.opus_projection_decoder_create(out_rate, channels, streams, coupled, matrix.raw, size.value, ctypes.byref(err)) for _ in range(2))
            mapped = "matrix " + ",".join(map(str, struct.unpack(f"<{size.value // 2}h", matrix.raw)))
        else:
            dec = opus.lib.opus_multistream_decoder_create(out_rate, len(table), streams, coupled, (ctypes.c_ubyte * 255)(*table), ctypes.byref(err))
            mapped = ",".join(map(str, table))
        assert err.value == 0, (name, err.value)
        if gain:
            opus.ms_ctl("decoder", dec, OPUS_SET_GAIN, ctypes.c_int(gain))
        if phase is not None:
            opus.ms_ctl("decoder", dec, OPUS_SET_PHASE_INVERSION_DISABLED, ctypes.c_int(phase))
        pcm = (globals().get(kind) or getattr(base, kind))(rate, channels, frame * packets, len(name))
        coded, modes = [], set()
        for p in range(packets):
            change = events.get("each", {}).get(p, {})
            if change and events.get("fresh"):
                enc = opus.lib.opus_multistream_encoder_create(*encoder_layout, ctypes.byref(err))
                assert err.value == 0, (name, err.value)
                change = {**settings, **change}
            for k, v in change.items():
                opus.ms_ctl("encoder", enc, k, ctypes.c_int(v))
            if name == "gain_down_mode_switches":
                mode = (base.MODE_SILK_ONLY, base.MODE_CELT_ONLY, base.MODE_HYBRID, base.MODE_SILK_ONLY, base.MODE_HYBRID, base.MODE_CELT_ONLY)[p // 4 % 6]
                opus.ms_ctl("encoder", enc, base.OPUS_SET_BANDWIDTH, ctypes.c_int(1103 if mode == base.MODE_SILK_ONLY else 1105))
                opus.ms_ctl("encoder", enc, base.OPUS_SET_FORCE_MODE, ctypes.c_int(mode))
            part = pcm[p * frame * channels:(p + 1) * frame * channels]
            packet = ctypes.create_string_buffer(8000)
            n = encode(enc, (ctypes.c_short * len(part))(*part), frame, packet, 8000)
            assert n > 0, (name, n)
            coded.append(packet.raw[:n])
            modes.add(packet.raw[0] >> 3)
        out_frame, stream, out, ranges, pitches, copies = out_rate * us // 1_000_000, bytearray(), [], [], [], []
        for p, data in enumerate(coded):
            if p in events.get("reset", ()):
                stream += struct.pack("<H", 0xFFFD)
                assert opus.lib.opus_multistream_decoder_ctl(ctypes.c_void_p(dec), ctypes.c_int(OPUS_RESET_STATE)) == 0
            how = lost.get(p, -1)
            if how is None:
                continue
            samples = (ctypes.c_short * (5760 * len(table)))()
            if how < 0:
                want, record, source, copy = out_frame, struct.pack("<H", len(data)) + data, data, 0
            elif how == 0:
                want, record, source, copy = out_frame, struct.pack("<H", 0xFFFF), None, 0
            else:
                assert p + 1 not in lost, (name, p)
                copies += [opus.lib.opus_packet_has_lbrr(coded[p + 1], len(coded[p + 1]))] if streams == 1 else []
                want, record, source, copy = how * out_frame, struct.pack("<HH", 0xFFFE, how * us // 2500), coded[p + 1], 1
            stream += record
            n = decode(dec, source, len(source) if source else 0, samples, want, copy)
            assert n == want, (name, p, n)
            if family == PROJECTION:   # past full scale the int16 sums would wrap around, which the float ones do not
                floats = (ctypes.c_float * len(samples))()
                opus.lib.opus_projection_decode_float(exact, source, len(source) if source else 0, floats, want, copy)
                assert max(abs(a / 32768 - b) for a, b in zip(samples[:n * len(table)], floats)) < 1e-3, (name, p)
            out += samples[:n * len(table)]
            final = ctypes.c_uint32(0)
            opus.ms_ctl("decoder", dec, base.OPUS_GET_FINAL_RANGE, ctypes.byref(final), family)
            ranges.append(final.value)
            pitches.append(opus.pitch(dec) if streams == 1 else None)
        with open(os.path.join(OUT, name + ".opusp"), "wb") as f:
            f.write(bytes(stream))
        with open(os.path.join(OUT, name + ".pcm16.gz"), "wb") as f:
            f.write(gzip.compress(struct.pack(f"<{len(out)}h", *out), 9, mtime=0))
        rows.append("\t".join([name, str(out_rate), str(len(table)), str(streams), str(coupled), mapped, str(gain), str(us), ",".join(f"{r:X}" for r in ranges),
                               ",".join(map(str, pitches)) if streams == 1 else "-", "-" if phase is None else str(phase),
                               "".join(str(opus.lib.opus_packet_has_lbrr(d, len(d))) for p, d in enumerate(coded) if p not in lost) if streams == 1 else "-", notes]))
        full = sum(1 for v in out if abs(v) == 32767)
        print(f"{name}: {len(table)} channels of {streams} streams ({coupled} stereo), {len(stream)} B, first stream's configurations {sorted(modes)}, peak {max(map(abs, out))}, {full} samples at full scale"
              + (f", decode_fec with a copy there {sum(copies)} times of {len(copies)}" if copies else ""))
    with open(os.path.join(OUT, "cases.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

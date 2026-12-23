"""Fixtures for OpusMultistreamDecoderGpu and for OpusDecoderGpu's output gain: packets of LIBOPUS's multistream encoder and what its multistream decoder makes of them.

libopus is the 1.5.2 of make_opus_fixtures.py (FIXED POINT, intrinsics off), which has the class that calls it and the signals.

cases.tsv         name, samples a second, channels, streams, stereo streams, channel mapping (comma list), gain (1/256 dB), packet duration in microseconds, the decoder's
                  OPUS_GET_FINAL_RANGE after each packet (hexadecimal, comma list; 0 for a lost one), notes
<name>.opusp      per packet a little-endian uint16 length, then its bytes; 0xFFFF: the packet is lost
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
        l.opus_multistream_encode.argtypes = [p, ctypes.POINTER(ctypes.c_short), i, ctypes.c_char_p, i]
        l.opus_multistream_decode.argtypes = [p, ctypes.c_char_p, i, ctypes.POINTER(ctypes.c_short), i, i]

    def ms_ctl(self, coder, state, request, value):
        r = getattr(self.lib, f"opus_multistream_{coder}_ctl")(ctypes.c_void_p(state), ctypes.c_int(request), value)
        if r != 0:
            raise RuntimeError(f"{coder} ctl({request}) = {r}")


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


def main():
    opus = Multistream(sys.argv[1])
    os.makedirs(OUT, exist_ok=True)
    rows = [f"# {opus.lib.opus_get_version_string().decode()}, fixed point, intrinsics off"]
    for name, kind, rate, channels, us, packets, application, layout, settings, out_rate, out_mapping, gain, lost, notes in CASES:
        frame, err = rate * us // 1_000_000, ctypes.c_int(0)
        mapping = (ctypes.c_ubyte * 255)()
        if isinstance(layout, int):
            streams, coupled = ctypes.c_int(0), ctypes.c_int(0)
            enc = opus.lib.opus_multistream_surround_encoder_create(rate, channels, layout, ctypes.byref(streams), ctypes.byref(coupled), mapping, application, ctypes.byref(err))
            streams, coupled = streams.value, coupled.value
        else:
            streams, coupled = layout[:2]
            for c, m in enumerate(layout[2]):
                mapping[c] = m
            enc = opus.lib.opus_multistream_encoder_create(rate, channels, streams, coupled, mapping, application, ctypes.byref(err))
        assert err.value == 0, (name, err.value)
        for k, v in settings.items():
            opus.ms_ctl("encoder", enc, k, ctypes.c_int(v))
        table = out_mapping or list(mapping[:channels])
        dec = opus.lib.opus_multistream_decoder_create(out_rate, len(table), streams, coupled, (ctypes.c_ubyte * 255)(*table), ctypes.byref(err))
        assert err.value == 0, (name, err.value)
        if gain:
            opus.ms_ctl("decoder", dec, OPUS_SET_GAIN, ctypes.c_int(gain))
        pcm = getattr(base, kind)(rate, channels, frame * packets, len(name))
        out_frame, stream, out, ranges, modes = out_rate * us // 1_000_000, bytearray(), [], [], set()
        for p in range(packets):
            if "switches" in name:
                mode = (base.MODE_SILK_ONLY, base.MODE_CELT_ONLY, base.MODE_HYBRID, base.MODE_SILK_ONLY, base.MODE_HYBRID, base.MODE_CELT_ONLY)[p // 4 % 6]
                opus.ms_ctl("encoder", enc, base.OPUS_SET_BANDWIDTH, ctypes.c_int(1103 if mode == base.MODE_SILK_ONLY else 1105))
                opus.ms_ctl("encoder", enc, base.OPUS_SET_FORCE_MODE, ctypes.c_int(mode))
            part = pcm[p * frame * channels:(p + 1) * frame * channels]
            packet = ctypes.create_string_buffer(8000)
            n = opus.lib.opus_multistream_encode(enc, (ctypes.c_short * len(part))(*part), frame, packet, 8000)
            assert n > 0, (name, n)
            data = packet.raw[:n]
            modes.add(data[0] >> 3)
            samples = (ctypes.c_short * (5760 * len(table)))()
            if p in lost:
                stream += struct.pack("<H", 0xFFFF)
                n = opus.lib.opus_multistream_decode(dec, None, 0, samples, out_frame, 0)
            else:
                stream += struct.pack("<H", len(data)) + data
                n = opus.lib.opus_multistream_decode(dec, data, len(data), samples, out_frame, 0)
            assert n == out_frame, (name, p, n)
            out += samples[:n * len(table)]
            final = ctypes.c_uint32(0)
            opus.ms_ctl("decoder", dec, base.OPUS_GET_FINAL_RANGE, ctypes.byref(final))
            ranges.append(0 if p in lost else final.value)
        with open(os.path.join(OUT, name + ".opusp"), "wb") as f:
            f.write(bytes(stream))
        with open(os.path.join(OUT, name + ".pcm16.gz"), "wb") as f:
            f.write(gzip.compress(struct.pack(f"<{len(out)}h", *out), 9, mtime=0))
        rows.append("\t".join([name, str(out_rate), str(len(table)), str(streams), str(coupled), ",".join(map(str, table)), str(gain), str(us), ",".join(f"{r:X}" for r in ranges), notes]))
        full = sum(1 for v in out if abs(v) == 32767)
        print(f"{name}: {len(table)} channels of {streams} streams ({coupled} stereo), {len(stream)} B, first stream's configurations {sorted(modes)}, peak {max(map(abs, out))}, {full} samples at full scale")
    with open(os.path.join(OUT, "cases.tsv"), "w", newline="\n") as f:
        f.write("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()

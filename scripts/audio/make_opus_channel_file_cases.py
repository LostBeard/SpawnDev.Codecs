"""Prints the table of CodecsTestBase.OpusFileChannelsTests.cs: what libopus makes of the test's tones.

    py -3 scripts/audio/make_opus_channel_file_cases.py <opus.dll>

The DLL is libopus 1.5.2 built with OPUS_FIXED_POINT (as for make_opus_multistream_encoder_fixtures.py). Each case is a quarter of a second of 48 kHz sound, one tone a channel, encoded
with what OggOpusEncoder sets by default (64000 b/s a stream and 32000 more for a stereo one, complexity 9, unconstrained variable rate, CELT). For each: the packets, their bytes, the
start of the SHA-256 of all of them one after the other, and the lowest signal to noise ratio of a channel after libopus's decoder.

The test's input has the channels in the order of a WAVE file; libopus gets those of family 1 in Vorbis's order. ORDER says which of Vorbis's channels each of the WAVE file is, four bits
each from the lowest on (RFC 7845 section 5.1.1.2 and the channel mask of WAVEFORMATEXTENSIBLE).
"""
import ctypes
import hashlib
import importlib.util
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("multistream", os.path.join(HERE, "make_opus_multistream_fixtures.py"))
multistream = importlib.util.module_from_spec(spec)
spec.loader.exec_module(multistream)

AUDIO, RESTRICTED_LOWDELAY = 2049, 2051
ORDER = {3: 0x120, 5: 0x43120, 6: 0x435120, 7: 0x4356120, 8: 0x43657120}
SAMPLES = 12000
# channels, mapping family, milliseconds a packet
CASES = [(3, 1, 20), (4, 1, 20), (5, 1, 20), (6, 1, 20), (7, 1, 20), (8, 1, 20), (4, 2, 20), (6, 2, 20), (4, 3, 20), (11, 3, 20), (1, 255, 20), (10, 255, 20),
         (1, 0, 2.5), (2, 0, 5), (2, 0, 10), (1, 0, 40), (2, 0, 60), (1, 0, 80), (2, 0, 100), (2, 0, 120), (6, 1, 2.5), (6, 1, 120)]


def tone(channels, family, c):
    """Hertz. The fourth channel of 5.1 and more is the one of low frequencies."""
    return 100 if family == 1 and channels >= 6 and c == 3 else 200 + 170 * c


def main(dll):
    o = multistream.Multistream(dll)
    lib, i, p = o.lib, ctypes.c_int, ctypes.c_void_p
    lib.opus_encoder_create.restype = lib.opus_decoder_create.restype = p
    lib.opus_encode.argtypes = [p, ctypes.POINTER(ctypes.c_short), i, ctypes.c_char_p, i]
    lib.opus_decode.argtypes = [p, ctypes.c_char_p, i, ctypes.POINTER(ctypes.c_short), i, i]
    for channels, family, ms in CASES:
        application = RESTRICTED_LOWDELAY if ms < 10 else AUDIO
        streams, coupled, error = i(1), i(channels - 1), i()
        mapping = (ctypes.c_ubyte * 255)()
        gain, matrix = 1.0, None
        kind = {0: "", 3: "projection_"}.get(family, "multistream_")
        if family == 0:
            enc = lib.opus_encoder_create(48000, channels, application, ctypes.byref(error))
        elif family == 3:
            enc = lib.opus_projection_ambisonics_encoder_create(48000, channels, 3, ctypes.byref(streams), ctypes.byref(coupled), application, ctypes.byref(error))
        else:
            enc = lib.opus_multistream_surround_encoder_create(48000, channels, family, ctypes.byref(streams), ctypes.byref(coupled), mapping, application, ctypes.byref(error))
        assert error.value == 0, error.value
        ctl = getattr(lib, f"opus_{kind}encoder_ctl")
        rate = 64000 * streams.value + 32000 * coupled.value
        for request, value in (4002, rate), (4010, 9), (4006, 1), (4020, 0), (11002, 1002):
            r = ctl(p(enc), i(request), i(value))
            assert r == 0, (request, r)
        look = i()
        assert ctl(p(enc), i(4027), ctypes.byref(look)) == 0
        if family == 3:
            matrix = ctypes.create_string_buffer(2 * channels * (streams.value + coupled.value))
            q8 = i()
            assert ctl(p(enc), i(multistream.GET_MATRIX), matrix, i(len(matrix))) == 0
            assert ctl(p(enc), i(6001), ctypes.byref(q8)) == 0
            gain = 10 ** (q8.value / 5120)
            dec = lib.opus_projection_decoder_create(48000, channels, streams, coupled, matrix.raw, len(matrix), ctypes.byref(error))
        elif family == 0:
            dec = lib.opus_decoder_create(48000, channels, ctypes.byref(error))
        else:
            dec = lib.opus_multistream_decoder_create(48000, channels, streams, coupled, mapping, ctypes.byref(error))
        assert error.value == 0, error.value

        wave = [[round(6000 * math.sin(2 * math.pi * tone(channels, family, c) * n / 48000)) for n in range(SAMPLES)] for c in range(channels)]
        source = list(range(channels))                                          # the WAVE file's channel for each of libopus's
        if family == 1 and channels in ORDER:
            for c in range(channels):
                source[ORDER[channels] >> 4 * c & 15] = c
        frame = int(48 * ms)
        packets = -(-(SAMPLES + look.value) // frame)
        out = [[] for _ in range(channels)]
        coded = b""
        for k in range(packets):
            pcm = [wave[source[v]][n] if n < SAMPLES else 0 for n in range(k * frame, (k + 1) * frame) for v in range(channels)]
            packet = ctypes.create_string_buffer(100000)
            size = getattr(lib, f"opus_{kind}encode")(enc, (ctypes.c_short * len(pcm))(*pcm), frame, packet, len(packet))
            assert size > 0, size
            coded += packet.raw[:size]
            pcm = (ctypes.c_short * (frame * channels))()
            r = getattr(lib, f"opus_{kind}decode")(dec, packet.raw[:size], size, pcm, frame, 0)
            assert r == frame, r
            for v in range(channels):
                out[source[v]] += pcm[v::channels]
        worst = min(10 * math.log10(sum(v * v for v in wave[c]) / max(1, sum((wave[c][n] - out[c][look.value + n] * gain) ** 2 for n in range(SAMPLES)))) for c in range(channels))
        print(f'        ({channels}, {family}, {ms}, {packets}, {len(coded)}, "{hashlib.sha256(coded).hexdigest()[:16]}", {worst:.1f}),')


if __name__ == "__main__":
    main(sys.argv[1])

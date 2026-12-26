"""Small sound files as ffmpeg writes them (-bitexact), for SoundFileEncoderGpu's tests: TestData/SoundEnc/files.tsv.

    py -3.13 scripts/audio/make_sound_file_encoder_fixtures.py

The first line has the samples (32-bit floats, hex). Every other one: kind of file, form of samples, channels, rate, 1 if the order of bytes is not the kind's usual one, bytes to compare
(-1: all of them; with ADPCM, A-law and mu-law only the header, because ffmpeg does not quantize by G.711's decision levels), the file (hex).
The samples are multiples of 2^-16, among them halves of a step of 8 and 16 bits and some over full scale; ffmpeg cuts 24 bits off 32 instead of rounding, which is the same for them.
"""
import os, struct, subprocess, tempfile, random

out = os.path.join(os.path.dirname(__file__), "..", "..", "SpawnDev.Codecs.Demo.Shared", "TestData", "SoundEnc")
r = random.Random(5)
x = [r.randrange(-65536, 65536) / 65536 for _ in range(90)]
x += [k / 256 for k in range(-9, 9)] + [(2 * k + 1) / 65536 for k in range(-6, 6)] + [1.0, -1.0, 1.25, -1.5, 32767.5 / 32768, -32767.5 / 32768, 127.5 / 128, -127.5 / 128, 0.0]
x += [0.25] * (-len(x) % 1680)
x = x[:168]                                     # a multiple of 1, 2, 3, 4, 6, 7, 8
pcm = struct.pack("<%df" % len(x), *x)
layout = {1: "mono", 2: "stereo", 3: "3.0", 4: "quad", 6: "5.1", 7: "6.1", 8: "7.1"}
rows = []
def add(kind, form, codec, channels, rate, other=0, compare=-1):
    with tempfile.TemporaryDirectory() as d:
        raw, f = os.path.join(d, "in.raw"), os.path.join(d, "out." + {"Wav": "wav", "Wave64": "w64", "Aiff": "aiff", "Au": "au", "Caf": "caf"}[kind])
        open(raw, "wb").write(pcm)
        subprocess.run(["ffmpeg", "-v", "error", "-f", "f32le", "-ar", str(rate), "-ch_layout", layout[channels], "-i", raw, "-c:a", codec, "-bitexact", "-fflags", "+bitexact", f], check=True)
        b = open(f, "rb").read()
    if compare == 0: compare = len(b) - len(x) - (0 if kind in ("Au", "Caf") else len(x) & 1)
    rows.append("\t".join(map(str, (kind, form, channels, rate, other, compare, b.hex()))))
for ch, rate in ((1, 8000), (2, 44100), (3, 48000), (4, 22050), (6, 48000), (7, 96000), (8, 192000)):
    for form, codec in (("Int8", "pcm_u8"), ("Int16", "pcm_s16le"), ("Int24", "pcm_s24le"), ("Int32", "pcm_s32le"), ("Float32", "pcm_f32le"), ("Float64", "pcm_f64le")):
        add("Wav", form, codec, ch, rate)
for ch, rate in ((1, 11025), (2, 44101), (4, 176400)):
    for form, codec in (("Int8", "pcm_s8"), ("Int16", "pcm_s16be"), ("Int24", "pcm_s24be"), ("Int32", "pcm_s32be"), ("Float32", "pcm_f32be"), ("Float64", "pcm_f64be")):
        add("Aiff", form, codec, ch, rate); add("Au", form, codec, ch, rate)
        if ch < 3: add("Caf", form, codec, ch, rate, 1 if form != "Int8" else 0)
    add("Aiff", "Int16", "pcm_s16le", ch, rate, 1)
for ch in (1, 2):
    for form, codec in (("Int16", "pcm_s16le"), ("Int24", "pcm_s24le"), ("Int32", "pcm_s32le"), ("Float32", "pcm_f32le"), ("Float64", "pcm_f64le")): add("Caf", form, codec, ch, 48000)
    for form in ("Int8", "Int16"): add("Wave64", form, "pcm_u8" if form == "Int8" else "pcm_s16le", ch, 32000)
    for kind in ("Wav", "Aiff", "Au", "Caf"):
        for form, codec in (("ALaw", "pcm_alaw"), ("MuLaw", "pcm_mulaw")): add(kind, form, codec, ch, 8000, 0, 0)
for ch in (1, 2):    # ADPCM: the header (the codes differ: our search finds better ones)
    add("Wav", "AdpcmMicrosoft", "adpcm_ms", ch, 44100, 0, 90); add("Wav", "AdpcmIma", "adpcm_ima_wav", ch, 44100, 0, 60); add("Aiff", "AdpcmIma", "adpcm_ima_qt", ch, 44100, 0, 72)
os.makedirs(out, exist_ok=True)
open(os.path.join(out, "files.tsv"), "w", newline="\n").write(pcm.hex() + "\n" + "\n".join(rows) + "\n")
print(len(rows), "files,", os.path.getsize(os.path.join(out, "files.tsv")), "bytes")

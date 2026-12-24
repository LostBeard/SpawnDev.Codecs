"""FLAC files of our encoder against libFLAC.

    python check_flac_encoder.py <flacref.dll> check <folder>     every name.flac in the folder (written by the FlacEncoderGpu_ tests with CODECS_DUMP_DIR set): libFLAC decodes it
                                                                  without an error to the samples of name.s32 (interleaved int32), with the right MD5, accepts its metadata blocks and
                                                                  finds samples by seeking
    python check_flac_encoder.py <flacref.dll> blocks <fixture>   writes a file with one of each metadata block by libFLAC (TestData/FlacEnc/blocks_libflac.bin: the bytes before the sound)
    python check_flac_encoder.py <flacref.dll> sizes <folder>     sizes of libFLAC's files of each name.s16 (interleaved stereo, 44100 Hz) at its levels

flacref.dll: flacref/build.bat makes it from libFLAC's sources.
"""
import ctypes, glob, os, sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np

L = ctypes.CDLL(os.path.abspath(sys.argv[1]))
for name in ("flacref_encode", "flacref_decode", "flacref_blocks"):
    getattr(L, name).restype = ctypes.c_longlong
Ints = ctypes.POINTER(ctypes.c_int)
OPTIONS = "level block order precision minpo maxpo ms loose exhaustive psearch subset limit escape".split()


def options(**k):
    return (ctypes.c_int * 13)(*[k.get(n, -1) for n in OPTIONS])


def encode(pcm, channels, bits, rate, windows=b"", **k):
    pcm = np.ascontiguousarray(pcm, np.int32)
    out = ctypes.create_string_buffer(pcm.size * 5 + 100000)
    n = L.flacref_encode(pcm.ctypes.data_as(Ints), ctypes.c_longlong(pcm.size // channels), channels, bits, rate, options(**k), windows, out, ctypes.c_longlong(len(out)))
    assert n > 0, f"libFLAC refuses: {n}"
    return out.raw[:n]


def decode(data, most, seek=-1):
    out = np.zeros(max(1, most), np.int32)
    info = (ctypes.c_int * 7)()
    n = L.flacref_decode(data, ctypes.c_longlong(len(data)), ctypes.c_longlong(seek), out.ctypes.data_as(Ints), ctypes.c_longlong(most), info)
    return out[:max(0, min(n, most))], n, list(info)


def check(path):
    data = open(path, "rb").read()
    pcm = np.fromfile(path[:-5] + ".s32", "<i4")
    got, n, (errors, md5, bits, rate, channels, illegal, types) = decode(data, pcm.size + 8 * 65536)
    if n != pcm.size or not np.array_equal(got, pcm):
        return f"{n} values, {pcm.size} encoded, or others"
    if errors or (pcm.size and not md5) or illegal:
        return f"{errors} errors, MD5 right: {md5}, {illegal} metadata blocks against the rules"
    if pcm.size:
        for at in sorted({0, 1, *(int(x * (pcm.size // channels - 1)) for x in (0.13, 0.5, 0.77, 1))}):
            if at * channels >= pcm.size:
                continue
            got, n, info = decode(data, 65536 * channels, at)
            if info[0] or n <= 0 or not np.array_equal(got[:n], pcm[at * channels:at * channels + n]):
                return f"seeking to sample {at}: {n} values, {info[0]} errors"
    return None


def main():
    what, where = sys.argv[2], sys.argv[3]
    if what == "check":
        files = sorted(glob.glob(os.path.join(where, "*.flac")))
        with ThreadPoolExecutor(6) as pool:
            bad = [(f, r) for f, r in zip(files, pool.map(check, files)) if r]
        for f, r in bad:
            print(f"BAD {os.path.basename(f)}: {r}")
        print(f"{len(files)} files, {len(bad)} bad")
        sys.exit(1 if bad or not files else 0)
    if what == "blocks":
        n = 44100
        pcm = np.array([(i * 37 % 2000 - 1000) + (c * 5) for i in range(n) for c in range(2)], np.int32)
        out = ctypes.create_string_buffer(pcm.size * 5 + 100000)
        size = L.flacref_blocks(pcm.ctypes.data_as(Ints), ctypes.c_longlong(n), 2, 16, 44100, options(level=5, block=4096), out, ctypes.c_longlong(len(out)))
        assert size > 0, size
        data = out.raw[:size]
        at = 4
        while True:
            last = data[at] & 0x80
            at += 4 + int.from_bytes(data[at + 1:at + 4], "big")
            if last:
                break
        open(where, "wb").write(data[:at])
        print(f"{at} bytes")
    if what == "sizes":
        for f in sorted(glob.glob(os.path.join(where, "*.s16"))):
            x = np.fromfile(f, "<i2")
            r = [f"{l}: {len(encode(x, 2, 16, 44100, level=l))}" for l in (0, 2, 3, 4, 5, 6, 7, 8)]
            r.append(f"8 -e -p: {len(encode(x, 2, 16, 44100, level=8, exhaustive=1, psearch=1))}")
            print(os.path.basename(f), "  ".join(r))


if __name__ == "__main__":
    main()

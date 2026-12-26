"""zlib 1.3.1 with every setting of its compressor, through zlibref.dll (see zlibref/). Used by the fixture scripts."""
import ctypes, os

STRATEGIES = {"default": 0, "filtered": 1, "huffman": 2, "rle": 3, "fixed": 4}


class Settings(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int) for n in ("level", "windowBits", "memLevel", "strategy", "tuned", "good", "lazy", "nice", "chain",
                                            "hasHeader", "text", "os", "hcrc", "extraLength")] + [("time", ctypes.c_uint)]


_dll = ctypes.CDLL(os.environ.get("ZLIBREF_DLL", "D:/users/tj/Projects/_refs/zlibref/zlibref.dll"))
_dll.zlibref_version.restype = ctypes.c_char_p
_dll.zlibref_encode.restype = ctypes.c_longlong
_dll.zlibref_encode.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.POINTER(Settings), ctypes.c_char_p, ctypes.c_uint, ctypes.c_char_p,
                                ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint]


def version():
    return _dll.zlibref_version().decode()


def encode(raw, level=6, container="zlib", window_bits=15, mem_level=8, strategy="default", dictionary=b"", tuning=None, header=None):
    """The compressed bytes. container: zlib, raw or gzip; tuning: (good, lazy, nice, chain); header: a dict with text, time, os, hcrc, extra, name, comment."""
    s = Settings()
    s.level, s.memLevel, s.strategy = level, mem_level, STRATEGIES[strategy]
    s.windowBits = {"zlib": window_bits, "raw": -window_bits, "gzip": window_bits + 16}[container]
    if tuning:
        s.tuned = 1
        s.good, s.lazy, s.nice, s.chain = tuning
    h = header or {}
    extra = h.get("extra")
    if header is not None:
        s.hasHeader, s.text, s.os, s.hcrc, s.time = 1, h.get("text", 0), h.get("os", 255), h.get("hcrc", 0), h.get("time", 0)
        s.extraLength = len(extra or b"")
    capacity = len(raw) + (len(raw) >> 2) + 4096 + len(extra or b"") + len(h.get("name") or b"") + len(h.get("comment") or b"")
    out = ctypes.create_string_buffer(capacity)
    size = _dll.zlibref_encode(bytes(raw), len(raw), ctypes.byref(s), bytes(dictionary), len(dictionary), h.get("name"), h.get("comment"), extra, out, capacity)
    if size < 0:
        raise ValueError(f"zlib error {size}")
    return out.raw[:size]

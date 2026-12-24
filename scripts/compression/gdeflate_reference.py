"""Microsoft's GDeflate at every level, through gdeflateref.dll (see gdeflateref/). Used by the fixture scripts."""
import ctypes, os

_dll = ctypes.CDLL(os.environ.get("GDEFLATEREF_DLL", "D:/users/tj/Projects/_refs/gdeflateref/gdeflateref.dll"))
_dll.gdeflateref_bound.restype = ctypes.c_longlong
_dll.gdeflateref_bound.argtypes = [ctypes.c_ulonglong]
_dll.gdeflateref_encode.restype = ctypes.c_longlong
_dll.gdeflateref_encode.argtypes = [ctypes.c_char_p, ctypes.c_ulonglong, ctypes.c_uint, ctypes.c_char_p, ctypes.c_ulonglong]
_dll.gdeflateref_decode.argtypes = [ctypes.c_char_p, ctypes.c_ulonglong, ctypes.c_char_p, ctypes.c_ulonglong]


def encode(raw, level):
    """The whole tile stream (levels 0 to 12)."""
    capacity = _dll.gdeflateref_bound(len(raw))
    out = ctypes.create_string_buffer(capacity)
    size = _dll.gdeflateref_encode(bytes(raw), len(raw), level, out, capacity)
    if size < 0:
        raise ValueError("the reference failed")
    return out.raw[:size]


def decode(stream, size):
    """The bytes, or None when the reference refuses the stream."""
    out = ctypes.create_string_buffer(size)
    return out.raw if _dll.gdeflateref_decode(bytes(stream), len(stream), out, size) else None

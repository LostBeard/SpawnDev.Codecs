"""LZ4 1.10.0 with every setting of its compressors, through lz4ref.dll (see lz4ref/). Used by the fixture scripts."""
import ctypes, os


class Settings(ctypes.Structure):
    _fields_ = [(n, ctypes.c_int) for n in ("level", "blockSizeId", "linked", "blockChecksum", "contentChecksum", "contentSize", "favorDecSpeed")] + [("dictId", ctypes.c_uint)]


_dll = ctypes.CDLL(os.environ.get("LZ4REF_DLL", "D:/users/tj/Projects/_refs/lz4ref/lz4ref.dll"))
_dll.lz4ref_version.restype = ctypes.c_char_p
_dll.lz4ref_frame.restype = _dll.lz4ref_frame_bound.restype = _dll.lz4ref_unframe.restype = ctypes.c_longlong
_dll.lz4ref_frame.argtypes = [ctypes.c_char_p, ctypes.c_longlong, ctypes.POINTER(Settings), ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_longlong]
_dll.lz4ref_frame_bound.argtypes = [ctypes.c_longlong, ctypes.c_int]
_dll.lz4ref_unframe.argtypes = [ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_longlong, ctypes.c_char_p, ctypes.c_longlong]
_dll.lz4ref_block.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
_dll.lz4ref_block_dict.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]
_dll.lz4ref_unblock.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_int]


def version():
    return _dll.lz4ref_version().decode()


def frame(raw, level=0, block_size_id=4, linked=False, block_checksum=False, content_checksum=False, content_size=True, favor_dec_speed=False, dictionary=b"", dict_id=0):
    """An LZ4 frame. block_size_id: 4 = 64 KB, 5 = 256 KB, 6 = 1 MB, 7 = 4 MB."""
    s = Settings(level, block_size_id, linked, block_checksum, content_checksum, content_size, favor_dec_speed, dict_id)
    capacity = _dll.lz4ref_frame_bound(len(raw), block_size_id)
    out = ctypes.create_string_buffer(capacity)
    n = _dll.lz4ref_frame(bytes(raw), len(raw), ctypes.byref(s), bytes(dictionary), len(dictionary), out, capacity)
    if n < 0:
        raise ValueError("LZ4 error")
    return out.raw[:n]


def unframe(data, size, dictionary=b""):
    out = ctypes.create_string_buffer(size + 1)
    n = _dll.lz4ref_unframe(bytes(data), len(data), bytes(dictionary), len(dictionary), out, size + 1)
    if n < 0:
        raise ValueError("LZ4 error")
    return out.raw[:n]


def block(raw, level=0, favor_dec_speed=False, capacity=None, dictionary=b""):
    """A block without a frame, or b"" if it does not fit."""
    capacity = _dll.lz4ref_block_bound(len(raw)) if capacity is None else capacity
    out = ctypes.create_string_buffer(max(1, capacity))
    if dictionary:
        n = _dll.lz4ref_block_dict(bytes(raw), len(raw), level, favor_dec_speed, bytes(dictionary), len(dictionary), out, capacity)
    else:
        n = _dll.lz4ref_block(bytes(raw), len(raw), level, favor_dec_speed, out, capacity)
    return out.raw[:max(n, 0)]


def unblock(data, size, dictionary=b""):
    out = ctypes.create_string_buffer(size + 1)
    n = _dll.lz4ref_unblock(bytes(data), len(data), bytes(dictionary), len(dictionary), out, size)
    if n < 0:
        raise ValueError("LZ4 error")
    return out.raw[:n]

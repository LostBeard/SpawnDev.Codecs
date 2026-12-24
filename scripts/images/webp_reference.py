"""libwebp 1.6.0 with every setting, through webpref.dll (webpref/build.bat, which links libwebp's own Windows build)."""
import ctypes as C
import os

import numpy as np

DLL = os.environ.get("WEBPREF_DLL", r"D:\users\tj\Projects\_refs\webpref\webpref.dll")


class Config(C.Structure):
    """WebPConfig (src/webp/encode.h)."""
    _fields_ = [
        ("lossless", C.c_int), ("quality", C.c_float), ("method", C.c_int), ("image_hint", C.c_int),
        ("target_size", C.c_int), ("target_PSNR", C.c_float), ("segments", C.c_int), ("sns_strength", C.c_int),
        ("filter_strength", C.c_int), ("filter_sharpness", C.c_int), ("filter_type", C.c_int), ("autofilter", C.c_int),
        ("alpha_compression", C.c_int), ("alpha_filtering", C.c_int), ("alpha_quality", C.c_int), ("pass_", C.c_int),
        ("show_compressed", C.c_int), ("preprocessing", C.c_int), ("partitions", C.c_int), ("partition_limit", C.c_int),
        ("emulate_jpeg_size", C.c_int), ("thread_level", C.c_int), ("low_memory", C.c_int), ("near_lossless", C.c_int),
        ("exact", C.c_int), ("use_delta_palette", C.c_int), ("use_sharp_yuv", C.c_int), ("qmin", C.c_int), ("qmax", C.c_int)]


class Stats(C.Structure):
    """WebPAuxStats."""
    _fields_ = [
        ("coded_size", C.c_int), ("PSNR", C.c_float * 5), ("block_count", C.c_int * 3), ("header_bytes", C.c_int * 2),
        ("residual_bytes", C.c_int * 12), ("segment_size", C.c_int * 4), ("segment_quant", C.c_int * 4), ("segment_level", C.c_int * 4),
        ("alpha_data_size", C.c_int), ("layer_data_size", C.c_int), ("lossless", C.c_uint32 * 9)]


lib = C.CDLL(DLL)
lib.webpref_config.argtypes = [C.POINTER(Config), C.c_int, C.c_float]
lib.webpref_valid.argtypes = [C.POINTER(Config)]
for f in (lib.webpref_encode, lib.webpref_encode_yuv):
    f.argtypes = [C.c_char_p, C.c_int, C.c_int, C.POINTER(Config), C.c_void_p, C.c_int, C.POINTER(Stats)]
lib.webpref_import.argtypes = [C.c_char_p, C.c_int, C.c_int, C.c_int, C.c_float] + [C.c_void_p] * 4
assert lib.webpref_version() == 0x010600, hex(lib.webpref_version())
assert lib.webpref_config_size() == C.sizeof(Config)

PRESETS = {"default": 0, "picture": 1, "photo": 2, "drawing": 3, "icon": 4, "text": 5}


def config(preset="default", **settings):
    """A WebPConfig: the preset's settings, then those given by their libwebp names (pass_ for pass)."""
    c = Config()
    assert lib.webpref_config(C.byref(c), PRESETS[preset], settings.get("quality", 75.0))
    for name, value in settings.items():
        assert hasattr(c, name), name
        setattr(c, name, value)
    return c


def _encode(function, data, width, height, c):
    if not lib.webpref_valid(C.byref(c)):
        raise ValueError("WebPValidateConfig refuses these settings")
    capacity = width * height * 8 + (1 << 20)
    out = C.create_string_buffer(capacity)
    stats = Stats()
    n = function(data, width, height, C.byref(c), out, capacity, C.byref(stats))
    if n <= 0:
        raise RuntimeError(f"libwebp error {-n}")
    return out.raw[:n], stats


def encode_rgba(rgba, c):
    h, w = rgba.shape[:2]
    return _encode(lib.webpref_encode, rgba.tobytes(), w, h, c)


def encode_yuv(planes, width, height, c):
    """planes: Y, U, V without gaps."""
    return _encode(lib.webpref_encode_yuv, planes, width, height, c)


def import_rgba(rgba, how=0, dithering=0.0):
    """The planes WebPEncode makes of a picture: how = 0 plain, 1 sharp, 2 dithered. Returns Y, U, V, A (255 when opaque)."""
    h, w = rgba.shape[:2]
    cw, ch = (w + 1) // 2, (h + 1) // 2
    planes = [np.zeros((h, w), np.uint8), np.zeros((ch, cw), np.uint8), np.zeros((ch, cw), np.uint8), np.zeros((h, w), np.uint8)]
    assert lib.webpref_import(rgba.tobytes(), w, h, how, dithering, *[p.ctypes.data for p in planes])
    return planes

"""What PsdDecoderGpu has to show, from psd-tools' samples (MIT licence, the standard PSD reader): the merged picture and every layer as RGBA of 8 or 16 bits.

psd-tools gives the stored samples (decompressed, big endian); the colours are converted here, exactly, and rounded to the nearest value. Its own pictures are coarser
(16 bits are cut to 8, 32 bits to 256 linear steps), so they only confirm the conversion to within that error (make_psd_decoder_fixtures.py does that)."""
import numpy as np

BITMAP, GRAY, INDEXED, RGB, CMYK, MULTICHANNEL, DUOTONE, LAB = 0, 1, 2, 3, 4, 7, 8, 9
COLOURS = {BITMAP: 1, GRAY: 1, INDEXED: 1, RGB: 3, CMYK: 4, MULTICHANNEL: 1, DUOTONE: 1, LAB: 3}


def samples(data, width, height, depth):
    """A channel's bytes as an array (height, width): integers, 32 bits as floats, 1 bit as 0 and 1 with 1 = white."""
    if depth == 1:
        row = (width + 7) // 8
        bits = np.unpackbits(np.frombuffer(data, np.uint8, count=row * height).reshape(height, row), axis=1)[:, :width]
        return 1 - bits.astype(np.int64)
    kind = {8: '>u1', 16: '>u2', 32: '>f4'}[depth]
    a = np.frombuffer(data, kind, count=width * height).reshape(height, width)
    return a.astype(np.float64) if depth == 32 else a.astype(np.int64)


def scaled(v, m, o):
    return (v * o + m // 2) // m


def unit(v, o):
    v = np.where(np.isnan(v), 0.0, np.clip(v, 0.0, 1.0))
    return np.floor(v * o + 0.5).astype(np.int64)


def srgb(v):
    v = np.where(np.isnan(v), 0.0, np.clip(v, 0.0, 1.0))
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.power(np.maximum(v, 1e-9), 1 / 2.4) - 0.055)


def lab(l, a, b):
    """CIE L*a*b* (D50, as Photoshop's) to sRGB: Bruce Lindbloom's matrix, as psd-tools has it."""
    fy = (l + 16) / 116
    f = np.stack([fy + a / 500, fy, fy - b / 200])
    xyz = np.where(f ** 3 > 216 / 24389, f ** 3, (116 * f - 16) / (24389 / 27)) * np.array([0.96422, 1.0, 0.82521])[:, None, None]
    m = np.array([[3.1338561, -1.6168667, -0.4906146], [-0.9787684, 1.9161415, 0.0334540], [0.0719453, -0.2289914, 1.4052427]])
    return [srgb(np.tensordot(r, xyz, 1)) for r in m]


def picture(planes, alpha, mode, depth, bits, palette=None, transparent=-1, matted=False):
    """planes: the colour channels as samples() gives them; alpha: one or None; matted: the colours lie on white (merged RGB and gray pictures with transparency)."""
    o, m = (1 << bits) - 1, {1: 1, 8: 255, 16: 65535, 32: 0}[depth]
    h, w = planes[0].shape
    a_out = np.full((h, w), o, np.int64)
    if alpha is not None:
        a_out = unit(alpha, o) if depth == 32 else scaled(alpha, m, o)
    if mode == INDEXED:
        table = np.frombuffer(palette, np.uint8, count=768).reshape(3, 256).astype(np.int64)
        rgb = [scaled(table[c][planes[0]], 255, o) for c in range(3)]
        if 0 <= transparent < 256:
            a_out = np.where(planes[0] == transparent, 0, a_out)
    elif mode == CMYK:
        if depth == 32:
            rgb = [unit(planes[c] * planes[3], o) for c in range(3)]
        else:
            rgb = [(planes[c] * planes[3] * o + m * m // 2) // (m * m) for c in range(3)]
    elif mode == LAB:
        l, a, b = planes[:3]
        if depth == 8:
            l, a, b = l * (100 / 255), a - 128.0, b - 128.0
        elif depth == 16:
            l, a, b = l * (100 / 65535), a / 256 - 128, b / 256 - 128
        else:
            l, a, b = l * 100, a * 255 - 128, b * 255 - 128
        rgb = [unit(c, o) for c in lab(l, a, b)]
    else:
        source = planes[:3] if mode == RGB else [planes[0]] * 3
        if depth == 32:
            if matted and alpha is not None:
                source = [np.where(alpha > 0, (c + alpha - 1) / np.where(alpha > 0, alpha, 1), c) for c in source]
            rgb = [unit(srgb(c), o) for c in source]
        elif matted and alpha is not None:
            under = np.where(alpha > 0, alpha, 1)
            rgb = [np.where(alpha > 0, (np.maximum(c + alpha - m, 0) * o + under // 2) // under, scaled(c, m, o)) for c in source]
        else:
            rgb = [scaled(c, m, o) for c in source]
    return np.stack(rgb + [a_out], axis=-1).astype(np.uint8 if bits == 8 else np.uint16)


def merged_alpha(mode, channels, layer_count, keys, alpha_ids, described):
    """The channel with the merged picture's transparency, or -1; the others beyond the colours are saved selections and spot colours. keys: the document's tagged blocks,
    alpha_ids: resource 1053 (0 is the transparency), described: there is a resource 1007 or 1077, which tells what every channel beyond the colours is."""
    colours = COLOURS[mode]
    if mode == MULTICHANNEL or channels <= colours:
        return -1
    if layer_count < 0:
        return colours
    if alpha_ids and 0 in alpha_ids:
        at = channels - len(alpha_ids) + list(alpha_ids).index(0)
        return at if at >= colours else -1
    if any(k in keys for k in ('Mtrn', 'Mt16', 'Mt32')):
        return colours
    # a file of a program that writes no layers and says nothing: RGBA
    return colours if layer_count == 0 and not alpha_ids and not described and channels == colours + 1 else -1

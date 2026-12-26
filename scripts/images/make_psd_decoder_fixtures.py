"""Files for the PsdDecoderGpu tests and what they have to show (TestData/Psd).

  py -3.13 -P scripts/images/make_psd_decoder_fixtures.py <folder with the unpacked psd-tools wheel> <psd-tools' tests/psd_files> [<folder>]

With a folder: the same for every file psd-tools has, into that folder (PsdDecoderGpu_AFolderOfFiles, CODECS_PSD_DIR).

Two kinds of files: some of psd-tools' own test files (MIT licence, mostly written by Photoshop, two by GIMP), and files written here (write_psd) for what they do not have:
every compression with every depth in both versions, odd run lengths, layers that lie outside, masks, missing channels, names without Unicode.
psd-tools is the judge of every stored sample and every fact about the layers; psd_reference.py turns the samples into colours.

<name>.psd, <name>.json (facts, SHA-256 of every channel's samples), <name>.8.z / .16.z (zlib: the merged picture as RGBA of 8 and 16 bits, then every layer's)."""
import hashlib, io, json, logging, os, shutil, struct, sys, warnings, zlib
sys.path[:0] = [sys.argv[1], os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import psd_reference as R
from psd_tools import PSDImage
from psd_tools.psd import PSD
from psd_tools.compression import PSDDecompressionWarning, encode_prediction, encode_rle

OUT = 'SpawnDev.Codecs.Demo.Shared/TestData/Psd'
FILES = sys.argv[2]
logging.disable(logging.CRITICAL)
warnings.simplefilter('error', PSDDecompressionWarning)     # (psd-tools warns when it replaces a channel that it cannot read)

# ---------------------------------------------------------------------------------------------------- a writer

def runs(row, rng):
    """PackBits as nobody writes it but everybody has to read it: short literals, runs of 2, empty instructions (128)."""
    out, i = bytearray(), 0
    while i < len(row):
        if rng.random() < 0.1:
            out.append(128)
        n = 1
        while i + n < len(row) and n < 128 and row[i + n] == row[i]:
            n += 1
        if n >= 2 and rng.random() < 0.9:
            n = n if rng.random() < 0.7 else int(rng.integers(2, n + 1))
            out += bytes((257 - n, row[i]))
        else:
            n = min(len(row) - i, int(rng.integers(1, 129)))
            out += bytes((n - 1,)) + row[i:i + n]
        i += n
    return bytes(out)


def pack(raw, compression, width, height, depth, version, rng=None):
    """Compressed bytes of raw rows, without the compression word."""
    if compression == 0:
        return raw
    if compression == 1:
        if rng is None:
            return encode_rle(raw, width, height, depth, version)
        n = (width * depth + 7) // 8
        rows = [runs(raw[y * n:(y + 1) * n], rng) for y in range(height)]
        return struct.pack('>%d%s' % (height, 'H' if version == 1 else 'I'), *map(len, rows)) + b''.join(rows)
    return zlib.compress(raw if compression == 2 else encode_prediction(raw, width, height, depth), 6)


def block(key, data, version=1, padding=1):
    big = version == 2 and key in (b'LMsk', b'Lr16', b'Lr32', b'Layr', b'Mt16', b'Mt32', b'Mtrn', b'Alph', b'FMsk', b'lnk2', b'FEid', b'FXid', b'PxSD')
    data += bytes(-len(data) % 2)
    return b'8BIM' + key + struct.pack('>Q' if big else '>I', len(data)) + data + bytes(-len(data) % padding)


def luni(name):
    u = name.encode('utf-16-be')
    return block(b'luni', struct.pack('>I', len(u) // 2) + u + bytes(-len(u) % 4))


def resource(number, data, name=b''):
    head = b'8BIM' + struct.pack('>H', number) + bytes((len(name),)) + name
    return head + bytes(len(head) % 2) + struct.pack('>I', len(data)) + data + bytes(len(data) % 2)


def layer(rect, channels, name='', blend=b'norm', opacity=255, clipped=0, flags=8, mask=None, blocks=(), pascal=None, unicode=True):
    """rect: left, top, right, bottom; channels: (id, compression, compressed bytes or None)."""
    return dict(rect=rect, channels=channels, name=name, blend=blend, opacity=opacity, clipped=clipped, flags=flags, mask=mask or b'', blocks=list(blocks),
                pascal=name.encode('ascii', 'replace') if pascal is None else pascal, unicode=unicode)


def layer_section(layers, version, negative):
    size = '>hI' if version == 1 else '>hQ'
    records, data = b'', b''
    for l in layers:
        left, top, right, bottom = l['rect']
        records += struct.pack('>4iH', top, left, bottom, right, len(l['channels']))
        for number, compression, body in l['channels']:
            body = b'' if body is None else struct.pack('>H', compression) + body
            records += struct.pack(size, number, len(body))
            data += body
        records += b'8BIM' + l['blend'] + bytes((l['opacity'], l['clipped'], l['flags'], 0))
        name = bytes((len(l['pascal']),)) + l['pascal']
        extra = struct.pack('>I', len(l['mask'])) + l['mask'] + struct.pack('>I', 0) + name + bytes(-len(name) % 4)
        extra += (luni(l['name']) if l['unicode'] else b'') + b''.join(l['blocks'])
        records += struct.pack('>I', len(extra)) + extra
    body = struct.pack('>h', -len(layers) if negative else len(layers)) + records + data
    return body + bytes(-len(body) % 4)


def write_psd(mode, depth, width, height, planes, compression, layers=(), version=1, negative=False, resources=b'', table=b'', rng=None, blocks=b'', merged=None):
    size = '>I' if version == 1 else '>Q'
    section = b''
    if layers or blocks:
        info = layer_section(layers, version, negative)
        if depth in (16, 32):     # as Photoshop: the list is in a block of its own
            section = struct.pack(size, 0) + struct.pack('>I', 0) + block(b'Lr16' if depth == 16 else b'Lr32', info, version, 4) + blocks
        else:
            section = struct.pack(size, len(info)) + info + struct.pack('>I', 0) + blocks
    body = merged if merged is not None else struct.pack('>H', compression) + pack(b''.join(planes), compression, width, height * len(planes), depth, version, rng)
    return (b'8BPS' + struct.pack('>H6xHIIHH', version, len(planes), height, width, depth, mode) + struct.pack('>I', len(table)) + table
            + struct.pack('>I', len(resources)) + resources + struct.pack(size, len(section)) + section + body)


def stored(a, depth):
    """Values 0 to 1 as the file has them."""
    if depth == 1:
        return np.packbits(a < 0.5, axis=1).tobytes()
    if depth == 32:
        return a.astype('>f4').tobytes()
    m = 255 if depth == 8 else 65535
    return np.floor(np.clip(a, 0, 1) * m + 0.5).astype('>u1' if depth == 8 else '>u2').tobytes()


def drawing(rng, width, height, planes):
    """Slopes, flat boxes and some noise: something for every way of packing."""
    y, x = np.mgrid[0:height, 0:width]
    out = []
    for p in range(planes):
        a = (x * (p + 1) / max(width, 1) + y / max(height, 1)) % 1.0
        for _ in range(4):
            x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, height))
            a[y0:y0 + 1 + height // 3, x0:x0 + 1 + width // 2] = rng.integers(0, 5) / 4
        a[height // 2:height // 2 + 3] = rng.random((height, width))[height // 2:height // 2 + 3]
        out.append(a)
    return out


def channel(rng, number, width, height, depth, compression, version, odd=False):
    raw = stored(drawing(rng, width, height, 1)[0], depth)
    return number, compression, pack(raw, compression, width, height, depth, version, rng if odd else None)


def made():
    rng = np.random.default_rng(1990)
    dpi = resource(1005, struct.pack('>IHHIHH', int(299.5 * 65536), 1, 1, 72 << 16, 1, 1))
    # every compression at every depth in both versions
    for version in (1, 2):
        for depth in (8, 16, 32):
            for c in range(4):
                w, h = 37, 23
                layers = [layer((x0, y0, x0 + lw, y0 + lh), [channel(rng, n, lw, lh, depth, c if n < 1 else (c + n) % 4, version, odd=n == 2) for n in (-1, 0, 1, 2)][k:], 'L%d' % k)
                          for k, (x0, y0, lw, lh) in enumerate(((0, 0, w, h), (-5, 7, 11, 40)))]
                a = drawing(rng, w, h, 4)
                a[:3] = [p * a[3] + 1 - a[3] for p in a[:3]]
                said = block({8: b'Mtrn', 16: b'Mt16', 32: b'Mt32'}[depth], b'', version, 4)
                yield 'made_v%d_%d_c%d' % (version, depth, c), write_psd(R.RGB, depth, w, h, [stored(p, depth) for p in a], c, layers, version, c % 2 == 1, dpi, blocks=said, rng=rng if c == 1 else None)
    # the other colour modes with transparency, and their sizes
    for name, mode, depth, planes, c, w, h in (('gray_alpha_8', R.GRAY, 8, 2, 1, 65, 9), ('gray_alpha_16', R.GRAY, 16, 2, 3, 13, 21), ('cmyk_alpha_8', R.CMYK, 8, 5, 1, 30, 11),
                                               ('cmyk_alpha_16', R.CMYK, 16, 5, 2, 19, 14), ('lab_alpha_8', R.LAB, 8, 4, 0, 33, 12), ('lab_16', R.LAB, 16, 3, 3, 21, 17),
                                               ('duotone', R.DUOTONE, 8, 1, 1, 17, 5), ('multichannel', R.MULTICHANNEL, 8, 6, 1, 9, 8), ('spot', R.RGB, 8, 5, 1, 12, 12),
                                               ('bits_raw', R.BITMAP, 1, 1, 0, 43, 7), ('bits_rle', R.BITMAP, 1, 1, 1, 257, 19), ('bits_zip', R.BITMAP, 1, 1, 2, 8, 6)):
        a = drawing(rng, w, h, planes)
        about = resource(1077, struct.pack('>I', 1) + bytes(12) + b'\2' + bytes(12) + b'\2') if name == 'spot' else b''
        yield 'made_' + name, write_psd(mode, depth, w, h, [stored(p, depth) for p in a], c, resources=about, rng=rng, version=2 if name in ('bits_rle', 'cmyk_alpha_8') else 1)
    # a palette with a transparent entry
    index = rng.integers(0, 9, (31, 26), dtype=np.uint8)
    yield 'made_indexed', write_psd(R.INDEXED, 8, 26, 31, [index.tobytes()], 1, resources=resource(1046, b'\0\x09') + resource(1047, b'\0\4'), table=rng.integers(0, 256, 768, dtype=np.uint8).tobytes(), rng=rng)
    # everything a layer can have
    layers = []
    modes = [b'norm', b'diss', b'dark', b'mul ', b'idiv', b'lbrn', b'dkCl', b'lite', b'scrn', b'div ', b'lddg', b'lgCl', b'over', b'sLit', b'hLit', b'vLit', b'lLit', b'pLit', b'hMix',
             b'diff', b'smud', b'fsub', b'fdiv', b'hue ', b'sat ', b'colr', b'lum ', b'pass']
    section = lambda kind: block(b'lsct', struct.pack('>I', kind) + (b'8BIMpass' if kind in (1, 2) else b''))
    empty = [(n, 0, b'') for n in (-1, 0, 1, 2)]
    for k, key in enumerate(modes):
        w, h = 1 + k % 7, 1 + k * 3 % 11
        full = [channel(rng, n, w, h, 8, (k + n + 1) % 4, 1, odd=True) for n in (-1, 0, 1, 2)]
        if k in (3, 11, 12):
            layers.append(layer((0, 0, 0, 0), empty, '</Layer group>', flags=0x18, blocks=[section(3)]))
        layers.append(layer((k - 9, 20 - k, k - 9 + w, 20 - k + h), full if k % 5 else full[1:], 'Ebene %d \u00e4\u4e2d\U0001f642' % k if k % 3 else 'Layer %d' % k, key, 255 - 9 * k, k % 2,
                            8 | (2 if k % 4 == 1 else 0) | (1 if k % 6 == 2 else 0), blocks=[block(b'iOpa', bytes((200 - k, 0, 0, 0))), block(b'lyid', struct.pack('>I', 100 + k))]))
        if k in (6, 14, 20):
            layers.append(layer((0, 0, 0, 0), empty, 'Group %d' % k, b'norm', flags=0x18, blocks=[section(1 if k == 6 else 2)]))
    # names: MacRoman only, and longer than the short one
    layers.append(layer((2, 2, 5, 5), [channel(rng, n, 3, 3, 8, 1, 1) for n in (0, 1, 2)], pascal=bytes(range(0x80, 0x100)), unicode=False))
    layers.append(layer((2, 2, 5, 5), [channel(rng, n, 3, 3, 8, 1, 1) for n in (0, 1, 2)], 'long ' * 70, pascal=b'long ' * 51))
    # masks: with parameters, and the pair of a drawn mask and a rendered one
    mask = lambda l, t, w, h, colour, flags: struct.pack('>4iBB', t, l, t + h, l + w, colour, flags)
    body = [channel(rng, n, 8, 6, 8, 1, 1) for n in (-1, 0, 1, 2)]
    layers.append(layer((4, 4, 12, 10), body + [channel(rng, -2, 5, 9, 8, 3, 1)], 'mask', mask=mask(6, 1, 5, 9, 255, 0) + b'\0\0'))
    layers.append(layer((4, 4, 12, 10), body + [channel(rng, -2, 7, 3, 8, 0, 1)], 'mask with parameters', mask=mask(-2, 3, 7, 3, 0, 0x1b) + bytes((15, 128)) + struct.pack('>dBd', 2.5, 64, 0.75) + bytes(3)))
    layers.append(layer((4, 4, 12, 10), body + [channel(rng, -2, 7, 3, 8, 1, 1), channel(rng, -3, 6, 6, 8, 2, 1)], 'two masks',
                        mask=mask(0, 0, 7, 3, 0, 2) + bytes((4, 255)) + struct.pack('>4i', 1, 2, 7, 8)))
    # pixels missing: an adjustment layer (no rectangle), a rectangle without data, one channel of three
    layers.append(layer((0, 0, 0, 0), [(n, 0, None) for n in (-1, 0, 1, 2)], 'adjustment', blocks=[block(b'levl', bytes(632)), block(b'ZZZZ', b'abc')]))
    layers.append(layer((1, 1, 5, 4), [(-1, 0, b''), (0, 1, None), (1, 0, b''), (2, 0, b'')], 'no data'))
    a = drawing(rng, 40, 30, 3)
    yield 'made_layers', write_psd(R.RGB, 8, 40, 30, [stored(p, 8) for p in a], 1, layers, resources=resource(1057, struct.pack('>IB', 1, 0) + bytes(12), b'odd') + resource(4000, b'xyz', b'even'), rng=rng)
    # floats that are no colours: less than 0, more than 1, not a number, infinite
    odd = np.array([-1, -0.0, 1e-30, 0.0031, 0.0032, 0.5, 1, 1.5, 1e30, np.inf, -np.inf, np.nan] * 12, np.float32).reshape(12, 12)
    yield 'made_floats', write_psd(R.RGB, 32, 12, 12, [stored(p, 32) for p in (odd, np.roll(odd, 5, 1).T, odd.T, drawing(rng, 12, 12, 1)[0])], 1)
    # large enough for several launches of everything
    w, h = 900, 610
    y, x = np.mgrid[0:h, 0:w]
    a = [np.floor((x * (p + 1) + y * 3) / 64 % 32) * 8 / 255 for p in range(3)] + [(x // 90 + y // 70) % 3 % 2.0]     # (both bytes of a sample are the same)
    body = [(n, c, pack(stored(a[n % 4], 16), c, w, h, 16, 1)) for n, c in ((-1, 1), (0, 3), (1, 2), (2, 3))]
    yield 'made_large', write_psd(R.RGB, 16, w, h, [stored(p * a[3] + 1 - a[3], 16) for p in a[:3]] + [stored(a[3], 16)], 1, [layer((0, 0, w, h), body, 'large')], negative=True)


CHOSEN = '''16bit5x5.psd 16bit5x5.psb 32bit5x5.psd 32bit5x5.psb transparentbg-gimp.psd transparentbg-gimp.psb gray0.psd 1layer.psb group.psb hidden-groups.psb empty-layer.psb
layer-name-emoji.psd mask-vector-density.psd mask-density-vectormask.psd metadata.psd 0layers_tblocks.psd transparentbg.psd
colormodes/100x20_1bit_bitmap_rle.psd colormodes/20x5_1bit_bitmap.psd colormodes/4x4_1bit_bitmap.psd colormodes/4x4_16bit_grayscale.psd colormodes/4x4_32bit_grayscale.psd
colormodes/4x4_8bit_grayscale.psd colormodes/4x4_8bit_index_color.psd colormodes/4x4_16bit_multichannel.psd colormodes/4x4_8bit_duotone.psd colormodes/4x4_16bit_lab.psd
colormodes/4x4_8bit_lab.psd colormodes/4x4_16bit_rgb.psd colormodes/4x4_32bit_rgb.psd colormodes/4x4_8bit_rgba.psd descriptors/lab-color-swatches.psd gradients/noise-gradient-cmyk.psd
gradients/noise-gradient-lab.psd fill-scaled-blend/colordodge-flag0-fill128-cmyk-16bit.psd fill-scaled-blend/lineardodge-flag0-fill128-32bit.psd clipping-alpha/pixel_base_mask_normal.psd'''.split()

# ---------------------------------------------------------------------------------------------------- what the files have to show

def word(key):
    return (key.value if hasattr(key, 'value') else key).decode('latin1')


def sha(b):
    return hashlib.sha256(b).hexdigest()


def native(a, depth):
    """A channel as DecodeChannelAsync gives it: little endian, 1 bit as bytes 0 (black) and 255."""
    return (a * 255).astype(np.uint8).tobytes() if depth == 1 else a.astype({8: '<u1', 16: '<u2', 32: '<f4'}[depth]).tobytes()


def facts(data):
    psd = PSD.read(io.BytesIO(data))
    head, section, pictures = psd.header, psd.layer_and_mask_information, psd.image_resources
    mode, depth, w, h = int(head.color_mode), head.depth, head.width, head.height
    get = lambda n: pictures.get_data(n) if n in pictures else None
    info = psd._get_layer_info()
    count = info.layer_count if info else 0
    keys = [word(k) for k in section.tagged_blocks or ()]
    alpha = R.merged_alpha(mode, head.channels, count, keys, get(1053), 1007 in pictures or 1077 in pictures)
    planes = [R.samples(p, w, h, depth) for p in psd.image_data.get_data(head)]
    colours = R.COLOURS[mode]
    transparent = int(get(1047)) if get(1047) is not None else -1
    table = psd.color_mode_data.value if mode == R.INDEXED else None
    show = lambda bits, p, a, matted: R.picture(p, a, mode, depth, bits, table, transparent, matted).astype('<u1' if bits == 8 else '<u2').tobytes()
    pixels = {b: show(b, planes[:colours], planes[alpha] if alpha >= 0 else None, alpha >= 0 and mode in (R.RGB, R.GRAY)) for b in (8, 16)}
    version = get(1057)
    dpi = get(1005)
    icc, exif, xmp = get(1039), get(1058), get(1060)
    f = dict(version=head.version, mode=mode, depth=depth, width=w, height=h, channels=head.channels, alpha=alpha, transparent=transparent, merged=version is None or bool(version.has_composite),
             samples=[sha(native(p, depth)) for p in planes], dpi=[dpi.horizontal / 65536, dpi.vertical / 65536] if dpi else None,
             icc=sha(icc) if icc else None, exif=sha(exif) if exif else None, xmp=sha(xmp) if xmp else None, resources=[int(k) for k in pictures], layers=[])
    records = info.layer_records if info else []
    # the groups as psd-tools sees them
    place = {id(r): i for i, r in enumerate(records)}
    image = PSDImage(psd)
    parent = {}
    def walk(group, index):
        for l in group:
            parent[id(l._record)] = index
            if l.is_group():
                walk(l, place[id(l._record)])
    walk(image, -1)
    for i, (r, chs) in enumerate(zip(records, info.channel_image_data if info else [])):
        block_of = {word(k): v for k, v in r.tagged_blocks.items()}
        setting = next((block_of[k].data for k in ('lsct', 'lsdk') if k in block_of), None)
        kind = int(setting.kind) if setting else 0
        # (a group's blend mode is in its setting: for "pass through" the record says "normal")
        blend = setting.blend_mode if kind in (1, 2) and setting.blend_mode is not None else r.blend_mode
        name = block_of['luni'].data.value if 'luni' in block_of else r.name
        entry = dict(name=name, left=r.left, top=r.top, width=r.width, height=r.height, blend=word(blend), opacity=r.opacity, clipped=int(r.clipping), visible=r.flags.visible,
                     protected=r.flags.transparency_protected, kind=kind, group=parent.get(id(r)), blocks=list(block_of), channels=[], masks=[],
                     fill=int(block_of['iOpa'].data.value) if 'iOpa' in block_of else 255, id=int(block_of['lyid'].data.value) if 'lyid' in block_of else -1)
        m = r.mask_data
        if m:
            entry['masks'].append([m.left, m.top, m.width, m.height, m.background_color, int(m.flags.pos_relative_to_layer), int(m.flags.mask_disabled), int(m.flags.invert_mask), int(m.flags.user_mask_from_render)])
            if m.real_flags:
                entry['masks'].append([m.real_left, m.real_top, m.real_width, m.real_height, m.real_background_color, int(m.real_flags.pos_relative_to_layer), int(m.real_flags.mask_disabled),
                                       int(m.real_flags.invert_mask), int(m.real_flags.user_mask_from_render)])
            p = m.parameters
            entry['parameters'] = [p.user_mask_density, p.user_mask_feather, p.vector_mask_density, p.vector_mask_feather] if p else None
        got = {}
        for c, d, size in zip(r.channel_info, chs, r.channel_sizes):
            has = len(d.data) > 0 and size[0] * size[1] > 0
            if has:
                got[int(c.id)] = R.samples(d.get_data(*size, depth, head.version), *size, depth)
            entry['channels'].append([int(c.id), int(d.compression) if c.length >= 2 else -1, c.length, sha(native(got[int(c.id)], depth)) if has else None])
        entry['pixels'] = all(n in got for n in range(colours))
        if entry['pixels']:
            for b in pixels:
                pixels[b] += show(b, [got[n] for n in range(colours)], got.get(-1), False)
        f['layers'].append(entry)
    return f, pixels


def every():
    for folder, _, names in os.walk(FILES):
        for n in sorted(names):
            if n.lower().endswith(('.psd', '.psb')):
                path = os.path.join(folder, n)
                with open(path, 'rb') as file:
                    yield os.path.relpath(path, FILES).replace(os.sep, '_').replace('.', '_'), file.read()


if __name__ == '__main__':
    if len(sys.argv) > 3:
        OUT = sys.argv[3]     # (a new folder: nothing is deleted)
        os.makedirs(OUT)
    else:
        shutil.rmtree(OUT, ignore_errors=True)
        os.makedirs(OUT)
    files = every() if len(sys.argv) > 3 else [(n.replace('/', '_').rsplit('.', 1)[0] + ('_psb' if n.endswith('.psb') else ''), open(os.path.join(FILES, n), 'rb').read()) for n in CHOSEN] + list(made())
    total = count = 0
    for name, data in files:
        try:
            f, pixels = facts(data)
        except Exception as e:
            print('psd-tools cannot read', name, type(e).__name__, e)
            continue
        count += 1
        parts = {'psd': data, 'json': json.dumps(f, ensure_ascii=False).encode()} | {f'{b}.z': zlib.compress(p, 9) for b, p in pixels.items()}
        for end, content in parts.items():
            with open(f'{OUT}/{name}.{end}', 'wb') as file:
                file.write(content)
        size = sum(map(len, parts.values()))
        total += size
        print(name, f['width'], f['height'], 'mode', f['mode'], f['depth'], 'layers', len(f['layers']), 'alpha', f['alpha'], size)
    shutil.copy(os.path.join(FILES, '..', '..', 'LICENSE'), f'{OUT}/psd-tools-LICENSE.txt')
    print(count, 'files', total, 'bytes')

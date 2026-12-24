"""Checks the PSD writer's files with psd-tools (MIT licence), the standard PSD reader.

    py -3.13 -P scripts/images/check_psd_files.py <psd-tools' unpacked wheel> <folder>

<folder>: the folder "psd" that the tests PsdEncoderGpu_EveryModeDepthAndCompression, _FlatDocuments_AndDefaults, _Metadata_IsKept and _Batches_Views_LargePlanes write with
CODECS_DUMP_DIR set: every file with a list of lines that say what the document holds (CodecsTestBase.PsdWriterTests.cs: PsdExpected). psd-tools has to read the same lines
from the file, without a warning, and has to write the file's structure again byte for byte."""
import hashlib, io, logging, os, sys, warnings

sys.path[:0] = [sys.argv[1], os.path.dirname(os.path.abspath(__file__))]
import numpy as np
import psd_reference as R
from psd_tools import PSDImage
from psd_tools.psd import PSD
from psd_tools.psd.tagged_blocks import TYPES
from psd_tools.constants import Tag

# (blocks whose made bytes are not what the key promises: read as bytes)
for key in (Tag.PATTERNS1, Tag.COMPOSITOR_INFO, Tag.LEVELS):
    TYPES.pop(key, None)
OWN = (1005, 1006, 1039, 1045, 1046, 1047, 1053, 1058, 1060, 1077)


class Said(logging.Handler):
    def __init__(self):
        super().__init__(logging.WARNING)
        self.lines = []

    def emit(self, record):
        if not record.getMessage().startswith("Unknown key: b'ZZZZ'"):
            self.lines.append(record.getMessage())


said = Said()
logging.getLogger('psd_tools').addHandler(said)
logging.getLogger('psd_tools').propagate = False
sha = lambda b: hashlib.sha256(b).hexdigest()
raw = lambda data: data if isinstance(data, bytes) else data.tobytes()
word = lambda key: (key.value if hasattr(key, 'value') else key).decode('latin1')
number = lambda v: '-' if v is None else '%.6g' % v


def native(a, depth):
    return (a * 255).astype(np.uint8).tobytes() if depth == 1 else a.astype({8: '<u1', 16: '<u2', 32: '<f4'}[depth]).tobytes()


def mask_line(left, top, width, height, outside, flags):
    return (f'{left},{top} {width}x{height} outside {outside} relative {int(flags.pos_relative_to_layer)} off {int(flags.mask_disabled)} inverted {int(flags.invert_mask)} '
            f'rendered {int(flags.user_mask_from_render)}')


def read(data):
    psd = PSD.read(io.BytesIO(data))
    head, section, resources = psd.header, psd.layer_and_mask_information, psd.image_resources
    mode, depth, w, h = int(head.color_mode), head.depth, head.width, head.height
    get = lambda n: resources.get_data(n) if n in resources else None
    info = psd._get_layer_info()
    records = info.layer_records if info else []
    colours = 0 if mode == R.MULTICHANNEL else R.COLOURS[mode]
    keys = [word(k) for k in section.tagged_blocks or ()]
    alpha = R.merged_alpha(mode, head.channels, info.layer_count if info else 0, keys, get(1053), 1077 in resources)
    dpi, digest = get(1005), lambda n: '-' if n not in resources else sha(raw(resources[n].data))
    names = list(get(1045) or ())
    assert all(n.endswith('\0') for n in names), 'a channel name without the closing zero that Photoshop writes'
    lines = [f'version {head.version} mode {mode} depth {depth} {w}x{h} channels {head.channels} transparency {alpha}', f'dpi {number(dpi.horizontal / 65536)}',
             f'icc {digest(1039)} exif {digest(1058)} xmp {digest(1060)}', 'channel names ' + '|'.join(n[:-1] for n in names)]
    # what is said about the channels beyond the colours is as long as there are such channels
    beyond = head.channels - colours
    for n in (1006, 1045, 1053):
        assert len(get(n) or ()) == beyond, f'resource {n} has {len(get(n) or ())} entries for {beyond} channels'
    assert len(get(1077).alpha_channels if beyond else ()) == beyond, 'resource 1077'
    assert dpi.vertical == dpi.horizontal and dpi.horizontal_unit == dpi.vertical_unit == 1, 'resolution'
    for n in sorted(int(k) for k in resources if int(k) not in OWN):
        lines.append(f"resource {n} '{resources[n].name}' {sha(raw(resources[n].data))}")
    if mode == R.INDEXED:
        lines.append(f'* palette {sha(psd.color_mode_data.value)} of {int(get(1046))} transparent {-1 if get(1047) is None else int(get(1047))}')
    elif psd.color_mode_data.value and not (depth == 32 and len(psd.color_mode_data.value) == 112):
        lines.append(f'* colour mode data {sha(psd.color_mode_data.value)}')
    for k, b in (section.tagged_blocks or {}).items():
        if word(k) not in ('Lr16', 'Lr32', 'Mt16', 'Mt32'):
            lines.append(f'* document block {word(k)} {sha(b.data)}')
    for c, p in enumerate(psd.image_data.get_data(head)):
        lines.append(f'merged {c}: {sha(native(R.samples(p, w, h, depth), depth))}')
    place, parent = {id(r): i for i, r in enumerate(records)}, {}

    def walk(group, index):
        for l in group:
            parent[id(l._record)] = index
            if l.is_group():
                walk(l, place[id(l._record)])
    walk(PSDImage(psd), -1)
    for i, (r, channels) in enumerate(zip(records, info.channel_image_data if info else ())):
        blocks = {word(k): v for k, v in r.tagged_blocks.items()}
        setting = blocks['lsct'].data if 'lsct' in blocks else None
        kind = int(setting.kind) if setting else 0
        blend = setting.blend_mode if kind in (1, 2) else r.blend_mode
        fill, number_of = int(blocks['iOpa'].data.value) if 'iOpa' in blocks else 255, int(blocks['lyid'].data.value) if 'lyid' in blocks else -1
        # (psd-tools has no place in a group for the layers that end one)
        lines.append(f"layer {i}: '{blocks['luni'].data.value}' at {r.left},{r.top} {r.width}x{r.height} {word(blend)} opacity {r.opacity} fill {fill} clipped {int(r.clipping)} "
                     f"visible {int(r.flags.visible)} protected {int(r.flags.transparency_protected)} kind {kind} group {parent.get(id(r), '?')} id {number_of}")
        for k, b in blocks.items():
            if k not in ('luni', 'lsct', 'lyid', 'iOpa'):
                lines.append(f'* layer {i} block {k} {sha(b.data)}')
        if m := r.mask_data:
            lines.append(f'layer {i} mask ' + mask_line(m.left, m.top, m.width, m.height, m.background_color, m.flags))
            if m.real_flags:
                lines.append(f'layer {i} joined mask ' + mask_line(m.real_left, m.real_top, m.real_width, m.real_height, m.real_background_color, m.real_flags))
            p = m.parameters
            lines.append(f'layer {i} density {number(p and p.user_mask_density)} feather {number(p and p.user_mask_feather)} vector {number(p and p.vector_mask_density)} {number(p and p.vector_mask_feather)}')
        for c, d, size in zip(r.channel_info, channels, r.channel_sizes):
            lines.append(f'layer {i} channel {int(c.id)}: ' + (sha(native(R.samples(d.get_data(*size, depth, head.version), *size, depth), depth)) if len(d.data) else 'none'))
    again = io.BytesIO()
    psd.write(again)
    return lines, again.getvalue() == data


files = sorted(f[:-4] for f in os.listdir(sys.argv[2]) if f.endswith('.psd'))
bad, other = 0, []
for name in files:
    data = open(os.path.join(sys.argv[2], name + '.psd'), 'rb').read()
    want = open(os.path.join(sys.argv[2], name + '.txt'), encoding='utf-8').read().split('\n')
    said.lines.clear()
    try:
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter('always')
            got, same = read(data)
        got = [w if ' group ? ' in g and g.split(' group ? ')[0] == w.split(' group ')[0] else g for g, w in zip(got, want + [''] * len(got))]
        wrong = next((f'{g!r}, want {w!r}' for g, w in zip(got + ['nothing'] * len(want), want + ['nothing'] * len(got)) if g != w), None)
        wrong = wrong or next(iter(said.lines), None) or next((str(w.message) for w in warned), None)
        if not same:
            other.append(name)
    except Exception as e:
        wrong = f'{type(e).__name__}: {e}'
    if wrong:
        bad += 1
        print(f'{name}: {wrong}')
print(f'{len(files)} files, {bad} bad; {len(files) - len(other)} written again byte for byte by psd-tools' + (f', not {", ".join(other[:8])}' if other else ''))
sys.exit(bad > 0 or len(other) > 0 or not files)

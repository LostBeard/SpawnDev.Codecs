"""Fixtures for YuvToRgbGpu and the loaders in formats other than 4:2:0 (Docs/comfyui-loadvideo-yuv-to-rgb.md). ffmpeg is used as a black box.

1. planes.tsv: pictures of pseudo-random samples (the test makes the same ones: Lcg) in every chroma format, bit depth, matrix and range at sizes where the rules differ, and the
   MD5 of ffmpeg's bilinear 16-bit RGB times float32(1 / 65535), interleaved R, G, B float32. Rows with matrix 0 are planes of G, B and R: there the truth is value * float32(1 / most)
   (swscale takes RGB through YUV and is up to 1/255 off).
2. videos.tsv: per video file the size, bits, transfer characteristics (ffprobe) and one MD5 per picture. Files: libvpx's VP9 conformance vectors of profiles 1 to 3, and small ones
   written here by ffmpeg's libvpx-vp9 and libaom-av1 (ffmpeg's own test picture) with tags and formats that those lack.

Usage: python make_yuv_rgb_fixtures.py <repo root>
"""
import hashlib, json, os, subprocess, sys
import numpy as np

repo = sys.argv[1]
data = os.path.join(repo, 'SpawnDev.Codecs.Demo.Shared', 'TestData')
out = os.path.join(data, 'YuvRgb')
os.makedirs(out, exist_ok=True)

SUB = {'420': (1, 1), '422': (1, 0), '440': (0, 1), '444': (0, 0)}
SPACE = {1: 'bt709', 4: 'fcc', 6: 'smpte170m', 7: 'smpte240m', 9: 'bt2020nc'}
K = np.float32(1) / np.float32(65535)


def ffmpeg(*args, data=None):
    p = subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', *args], input=data, capture_output=True)
    if p.returncode or p.stderr:
        raise Exception(' '.join(args) + '\n' + p.stderr.decode()[:600])
    return p.stdout


def lcg(seed, count, bits):
    """state = state * 1664525 + 1013904223 mod 2^32; the sample is the state's top bits."""
    v = np.empty(count, dtype=np.int64)
    s = seed
    for i in range(count):
        s = (s * 1664525 + 1013904223) & 0xFFFFFFFF
        v[i] = s >> (32 - bits)
    return v


def md5_rgb(gbrp16, w, h):
    g, b, r = np.frombuffer(gbrp16, dtype='<u2').reshape(3, h, w)
    return hashlib.md5((np.stack([r, g, b], axis=2).astype(np.float32) * K).astype('<f4').tobytes()).hexdigest()


def md5_planes(raw, w, h, depth):
    """Planes of G, B, R in the full range: each value over the largest."""
    g, b, r = np.frombuffer(raw, dtype='<u2' if depth > 8 else 'u1').reshape(3, h, w)
    return hashlib.md5((np.stack([r, g, b], axis=2).astype(np.float32) * (np.float32(1) / np.float32((1 << depth) - 1))).astype('<f4').tobytes()).hexdigest()


sizes = [(64, 48), (37, 23), (7, 5), (3, 2), (1, 1), (200, 9), (13, 90), (101, 33)]
rows = []
for s in SUB:
    for depth in (8, 10, 12):
        for matrix in SPACE:
            for full in (0, 1):
                rows.append((37, 23, s, depth, matrix, full))
        for k, (w, h) in enumerate(sizes):
            if (w, h) != (37, 23):
                rows.append((w, h, s, depth, (1, 6, 9)[k % 3], k // 3 & 1))
for depth in (8, 10, 12):
    rows += [(37, 23, '444', depth, 0, 1), (3, 2, '444', depth, 0, 1)]
with open(os.path.join(out, 'planes.tsv'), 'w', newline='\n') as f:
    for n, (w, h, s, depth, matrix, full) in enumerate(rows):
        sx, sy = SUB[s]
        count = w * h + 2 * ((w + sx) >> sx) * ((h + sy) >> sy)
        raw = lcg(n + 1, count, depth).astype('<u2' if depth > 8 else 'u1').tobytes()
        if matrix == 0:
            md5 = md5_planes(raw, w, h, depth)
        else:
            md5 = md5_rgb(ffmpeg('-f', 'rawvideo', '-pix_fmt', f'yuv{s}p' + (f'{depth}le' if depth > 8 else ''), '-s', f'{w}x{h}', '-i', 'pipe:0', '-vf',
                                 f"setparams=range={'pc' if full else 'tv'}:colorspace={SPACE[matrix]},scale=flags=bilinear,format=gbrp16le", '-f', 'rawvideo', 'pipe:1', data=raw), w, h)
        f.write(f'{w}\t{h}\t{s}\t{depth}\t{matrix}\t{full}\t{md5}\n')
print(len(rows), 'pictures')

# files: name, pixel format, encoder arguments, tags
W, H, N = 98, 66, 4
VP9 = ['-c:v', 'libvpx-vp9', '-g', '100', '-cpu-used', '4', '-row-mt', '0', '-threads', '1']
AV1 = ['-c:v', 'libaom-av1', '-g', '100', '-cpu-used', '6', '-threads', '1', '-row-mt', '0']
def tags(space=None, full=False, transfer=None, primaries=None):
    """What the frames say of themselves: the encoder and the container take it from them."""
    return (space, full, f"setparams=range={'pc' if full else 'tv'}" + (f':colorspace={space}' if space else '') + (f':color_trc={transfer}' if transfer else '')
            + (f':color_primaries={primaries}' if primaries else ''))
files = [
    ('vp9_420_bt709.webm', 'yuv420p', VP9 + ['-crf', '30', '-b:v', '0'], tags('bt709', transfer='bt709')),
    ('vp9_420_10_bt2020_pq.mp4', 'yuv420p10le', VP9 + ['-crf', '30', '-b:v', '0'], tags('bt2020nc', transfer='smpte2084', primaries='bt2020')),
    ('vp9_444_smpte240_full.ivf', 'yuv444p', VP9 + ['-crf', '30', '-b:v', '0'], tags('smpte240m', full=True)),
    ('vp9_rgb_lossless.webm', 'gbrp', VP9 + ['-lossless', '1'], tags('gbr', full=True)),
    ('vp9_rgb_10.webm', 'gbrp10le', VP9 + ['-crf', '20', '-b:v', '0'], tags('gbr', full=True)),
    ('av1_444_bt709.mp4', 'yuv444p', AV1 + ['-crf', '30'], tags('bt709')),
    ('av1_422_10_bt2020.webm', 'yuv422p10le', AV1 + ['-crf', '30'], tags('bt2020nc', transfer='arib-std-b67', primaries='bt2020')),
    ('av1_420_12.ivf', 'yuv420p12le', AV1 + ['-crf', '30'], tags()),
    ('av1_444_12_full.mp4', 'yuv444p12le', AV1 + ['-crf', '30'], tags('bt709', full=True)),
    ('av1_420_bt709_full.webm', 'yuv420p', AV1 + ['-crf', '30'], tags('bt709', full=True)),
    ('av1_rgb.mp4', 'gbrp', AV1 + ['-crf', '10'], tags('gbr', full=True, transfer='iec61966-2-1', primaries='bt709')),
    ('av1_gray_10.webm', 'gray10le', AV1 + ['-crf', '30'], tags('bt709')),
]
paths = []
for name, pixels, args, (space, full, said) in files:
    path = os.path.join(out, name)
    conv = f'scale=out_color_matrix={space}:out_range=' + ('pc' if full else 'tv') if space and space != 'gbr' else 'scale'
    if pixels.startswith('gray'):
        conv += f',format={pixels.replace("gray", "yuv420p")},extractplanes=y'
    ffmpeg('-y', '-f', 'lavfi', '-i', f'testsrc2=size={W}x{H}:rate=24', '-frames:v', str(N), '-vf', f'{conv},format={pixels},{said}', *args, '-fflags', '+bitexact', '-flags:v', '+bitexact', path)
    paths.append((f'YuvRgb/{name}', path))
vectors = os.path.join(data, 'Vp9ConformanceProfiles')
paths += [(f'Vp9ConformanceProfiles/{n}', os.path.join(vectors, n)) for n in sorted(os.listdir(vectors)) if n.endswith('.webm')]
with open(os.path.join(out, 'videos.tsv'), 'w', newline='\n') as f:
    for name, path in paths:
        st = json.loads(subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'stream=width,height,pix_fmt:frame=color_space,color_range,color_transfer',
                                        '-read_intervals', '%+#1', '-of', 'json', path], capture_output=True, check=True).stdout)
        s, fr = st['streams'][0], st['frames'][0]
        w, h, pixels = s['width'], s['height'], s['pix_fmt']
        depth = 12 if '12' in pixels else 10 if '10' in pixels else 8
        transfer = {None: 2, 'bt709': 1, 'iec61966-2-1': 13, 'smpte2084': 16, 'arib-std-b67': 18}[fr.get('color_transfer')]
        if pixels.startswith('gbrp'):
            raw = ffmpeg('-i', path, '-f', 'rawvideo', '-pix_fmt', pixels, '-fps_mode', 'passthrough', 'pipe:1')
            size = w * h * 3 * (2 if depth > 8 else 1)
            md5s = [md5_planes(raw[at:at + size], w, h, depth) for at in range(0, len(raw), size)]
        else:
            # a picture without chroma: the same luma with grey chroma, in the stream's range (swscale would take any grey picture as full range)
            grey = ''
            if pixels.startswith('gray'):
                raw = ffmpeg('-i', path, '-f', 'rawvideo', '-pix_fmt', pixels, '-fps_mode', 'passthrough', 'pipe:1')
                luma = w * h * (2 if depth > 8 else 1)
                half = np.full(2 * ((w + 1) // 2) * ((h + 1) // 2), 1 << (depth - 1), dtype='<u2' if depth > 8 else 'u1').tobytes()
                raw = b''.join(raw[at:at + luma] + half for at in range(0, len(raw), luma))
                raw = ffmpeg('-f', 'rawvideo', '-pix_fmt', 'yuv420p' + (f'{depth}le' if depth > 8 else ''), '-s', f'{w}x{h}', '-i', 'pipe:0', '-vf',
                             f"setparams=range={fr['color_range']},scale=flags=bilinear,format=gbrp16le", '-f', 'rawvideo', 'pipe:1', data=raw)
            else:
                raw = ffmpeg('-i', path, '-vf', 'scale=flags=bilinear,format=gbrp16le', '-f', 'rawvideo', '-fps_mode', 'passthrough', 'pipe:1')
            size = w * h * 6
            md5s = [md5_rgb(raw[at:at + size], w, h) for at in range(0, len(raw), size)]
        f.write('\t'.join([name, str(w), str(h), str(depth), str(transfer), ','.join(md5s)]) + '\n')
        print(name, os.path.getsize(path), 'B', w, h, pixels, fr.get('color_space'), fr.get('color_range'), fr.get('color_transfer'), len(md5s), 'pictures')

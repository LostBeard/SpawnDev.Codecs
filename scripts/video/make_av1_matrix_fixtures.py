"""Fixtures for Av1DecoderGpu_QuantizerMatrices_MatchDav1d: AV1 files with quantizer matrices (using_qmatrix), which the decoder of every version up to 1.1.21 took for files without.

1. level_00 to level_14: a picture each, whose luma and chroma have that matrix level (15 is none). Noise over a test picture, so that every coefficient occurs.
2. aom_*: libaom's levels by the frame's quantizer, in 4:2:0, 4:2:2, 4:4:4 and without colour, 8 to 12 bits; with segments of different quantizers; with V's level apart from U's.
3. svt: SVT-AV1's.
4. iq_*: stills as libaom makes them for "image quality" (tune=iq), which turns the matrices on.
videos.tsv: per file the size, the pixel format and one MD5 per picture of the planes as ffmpeg's libdav1d decodes them (samples above 8 bits as 16-bit little endian). libaom's decoder has to
give the same, or this script stops.

Usage: python make_av1_matrix_fixtures.py <repo root>
"""
import hashlib, os, subprocess, sys

out = os.path.join(sys.argv[1], 'SpawnDev.Codecs.Demo.Shared', 'TestData', 'Av1Matrix')
os.makedirs(out, exist_ok=True)


def ffmpeg(*args):
    p = subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', *args], capture_output=True, env={**os.environ, 'SVT_LOG': '0'})
    if p.returncode:
        raise Exception(' '.join(args) + '\n' + p.stderr.decode()[:600])
    return p.stdout


def qm(least, most, more=''):
    return f'enable-qm=1:qm-min={least}:qm-max={most}' + (':' + more if more else '')


NOISE = ',noise=alls=14:all_seed=5:allf=t'
AOM = ['-c:v', 'libaom-av1', '-threads', '1', '-row-mt', '0', '-cpu-used', '4', '-g', '100']
STILL = ['-c:v', 'libaom-av1', '-threads', '1', '-usage', 'allintra', '-cpu-used', '4']
SVT = ['-c:v', 'libsvtav1', '-preset', '6', '-g', '100']
# name, picture, width, height, filter, pixel format, pictures, quality, encoder, its parameters
files = [(f'level_{n:02}', 'testsrc2', 104, 72, NOISE, 'yuv420p', 1, 24 + n, AOM, qm(n, n)) for n in range(15)] + [
    ('aom_420', 'testsrc2', 352, 288, '', 'yuv420p', 3, 30, AOM, qm(0, 15)),
    ('aom_large_420', 'gradients', 320, 256, ':seed=7', 'yuv420p', 2, 40, AOM, qm(3, 9)),
    ('aom_422_10', 'mandelbrot', 176, 144, '', 'yuv422p10le', 2, 28, AOM, qm(2, 8)),
    ('aom_444_12', 'testsrc2', 130, 98, NOISE, 'yuv444p12le', 2, 34, AOM, qm(1, 12)),
    ('aom_grey', 'mandelbrot', 160, 120, '', 'gray', 2, 26, AOM, qm(5, 11)),
    ('aom_segments', 'mandelbrot', 256, 192, '', 'yuv420p', 3, 30, AOM, qm(0, 10, 'aq-mode=1')),
    ('aom_v_apart', 'testsrc2', 176, 144, '', 'yuv444p', 2, 32, AOM, qm(0, 14, 'enable-chroma-deltaq=1:tune-content=screen')),
    ('svt', 'testsrc2', 256, 192, NOISE, 'yuv420p', 4, 36, SVT, 'enable-qm=1:qm-min=0:qm-max=12'),
    ('iq_420', 'mandelbrot', 176, 144, '', 'yuv420p', 1, 25, STILL, 'tune=iq'),
    ('iq_444_10', 'testsrc2', 128, 96, '', 'yuv444p10le', 1, 20, STILL, 'tune=iq'),
]
with open(os.path.join(out, 'videos.tsv'), 'w', newline='\n') as f:
    total = 0
    for name, picture, w, h, after, pixels, count, crf, encoder, params in files:
        path = os.path.join(out, name + '.mp4')
        source, after = (after, '') if after.startswith(':') else ('', after)
        rate = '' if picture == 'mandelbrot' else ':rate=24'
        ffmpeg('-y', '-f', 'lavfi', '-i', f'{picture}=size={w}x{h}{rate}{source}', '-frames:v', str(count), '-vf', f'format={pixels}{after}', *encoder, '-crf', str(crf), '-pix_fmt', pixels,
               '-svtav1-params' if encoder is SVT else '-aom-params', params, '-fflags', '+bitexact', '-flags:v', '+bitexact', path)
        raw = {d: ffmpeg('-c:v', d, '-i', path, '-f', 'rawvideo', '-pix_fmt', pixels, '-fps_mode', 'passthrough', 'pipe:1') for d in ('libdav1d', 'libaom-av1')}
        size = (w * h if 'gray' in pixels else w * h * 3 if '444' in pixels else w * h * 2 if '422' in pixels else w * h * 3 // 2) * (2 if '10' in pixels or '12' in pixels else 1)
        if raw['libdav1d'] != raw['libaom-av1'] or len(raw['libdav1d']) != size * count:
            raise Exception(f'{name}: the two decoders do not agree ({len(raw["libdav1d"])}, {len(raw["libaom-av1"])} bytes, {size * count} expected)')
        md5s = [hashlib.md5(raw['libdav1d'][at:at + size]).hexdigest() for at in range(0, size * count, size)]
        f.write('\t'.join([name + '.mp4', str(w), str(h), pixels, ','.join(md5s)]) + '\n')
        total += os.path.getsize(path)
        print(name, os.path.getsize(path), 'bytes', count, 'pictures')
    print(total, 'bytes in all')

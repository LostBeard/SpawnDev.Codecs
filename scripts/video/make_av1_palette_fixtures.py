"""Fixtures for Av1DecoderGpu_Palettes_MatchDav1d: AV1 files that the decoder of 1.1.17 to 1.1.20 drew with wrong palettes.

1. pair_*: AV1 allows a palette for every block from 8x8 to 64x64 and also for 4x16 and 16x4 (libaom av1_allow_palette), two of which start in one 8x8 position. The pictures
   consist of whole 64x64 areas, so that no block lies over an edge.
The pictures are ffmpeg's own test pictures, written by its libaom-av1. videos.tsv: per file the size, the pixel format and one MD5 per picture of the planes as ffmpeg's libdav1d
decodes them (samples above 8 bits as 16-bit little endian). libaom's decoder has to give the same, or this script stops.

Usage: python make_av1_palette_fixtures.py <repo root>
"""
import hashlib, os, subprocess, sys

out = os.path.join(sys.argv[1], 'SpawnDev.Codecs.Demo.Shared', 'TestData', 'Av1Palette')
os.makedirs(out, exist_ok=True)


def ffmpeg(*args):
    p = subprocess.run(['ffmpeg', '-hide_banner', '-v', 'error', *args], capture_output=True)
    if p.returncode or p.stderr:
        raise Exception(' '.join(args) + '\n' + p.stderr.decode()[:600])
    return p.stdout


SCREEN = 'tune-content=screen'
# name, picture, width, height, filter after the conversion to the pixel format, pixel format, pictures, quality, libaom parameters
files = [
    ('pair_420', 'testsrc2', 192, 128, '', 'yuv420p', 2, 20, SCREEN),
    ('pair_444', 'testsrc2', 256, 192, '', 'yuv444p', 1, 15, SCREEN),
]
with open(os.path.join(out, 'videos.tsv'), 'w', newline='\n') as f:
    for name, picture, w, h, after, pixels, count, crf, params in files:
        path = os.path.join(out, name + '.mp4')
        ffmpeg('-y', '-f', 'lavfi', '-i', f'{picture}=size={w}x{h}:rate=24', '-frames:v', str(count), '-vf', f'format={pixels}{after}', '-c:v', 'libaom-av1', '-g', '100', '-threads', '1',
               '-row-mt', '0', '-cpu-used', '4', '-crf', str(crf), *(['-aom-params', params] if params else []), '-fflags', '+bitexact', '-flags:v', '+bitexact', path)
        raw = {d: ffmpeg('-c:v', d, '-i', path, '-f', 'rawvideo', '-pix_fmt', pixels, '-fps_mode', 'passthrough', 'pipe:1') for d in ('libdav1d', 'libaom-av1')}
        size = (w * h * 3 if '444' in pixels else w * h * 3 // 2) * (2 if '10' in pixels else 1)
        if raw['libdav1d'] != raw['libaom-av1'] or len(raw['libdav1d']) != size * count:
            raise Exception(f'{name}: the two decoders do not agree')
        md5s = [hashlib.md5(raw['libdav1d'][at:at + size]).hexdigest() for at in range(0, size * count, size)]
        f.write('\t'.join([name + '.mp4', str(w), str(h), pixels, ','.join(md5s)]) + '\n')
        print(name, os.path.getsize(path), 'bytes', count, 'pictures')

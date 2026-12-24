"""Fixtures for Av1DecoderGpu_Palettes_MatchDav1d: AV1 files that the decoder of 1.1.17 to 1.1.20 drew with wrong palettes.

1. pair_*: AV1 allows a palette for every block from 8x8 to 64x64 and also for 4x16 and 16x4 (libaom av1_allow_palette), two of which start in one 8x8 position. The pictures
   consist of whole 64x64 areas, so that no block lies over an edge.
2. edge_*: a block may lie over the right or the bottom edge of the picture by almost half its size, and all of its color map is decoded. These were written over the maps of the
   next rows (right), of the chroma planes (bottom, 4:2:0) and over the parameters of the loop restoration (bottom, 4:4:4). libaom wrote no 4x16 and 16x4 blocks here.
3. chroma_420, default: in 4:2:0 the second of two 4x16 or 16x4 blocks has the palette of the chroma block that both share; its color map began inside that block and ended in the
   next one's. default: libaom with its default settings. Both have pairs of blocks too.
The pictures are ffmpeg's own test pictures, or few colours in a pattern, written by its libaom-av1. videos.tsv: per file the size, the pixel format and one MD5 per picture of the planes as ffmpeg's libdav1d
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
EDGE = SCREEN + ':enable-1to4-partitions=0'
COLOURS = (",geq=lum='50+45*mod(floor(X/5)+3*floor(Y/7)+floor(X*Y/90),4)':cb='90+25*mod(floor(X/6)+floor(Y/4),3)'"
           ":cr='100+20*mod(floor(X/4)+2*floor(Y/9),4)'")
# name, picture, width, height, filter after the conversion to the pixel format, pixel format, pictures, quality, libaom parameters
files = [
    ('pair_420', 'testsrc2', 192, 128, '', 'yuv420p', 2, 20, SCREEN),
    ('pair_444', 'testsrc2', 256, 192, '', 'yuv444p', 1, 15, SCREEN),
    ('edge_right_420', 'testsrc2', 168, 72, '', 'yuv420p', 2, 35, EDGE),
    ('edge_right_444', 'testsrc2', 98, 66, '', 'yuv444p', 2, 30, EDGE),
    ('edge_bottom_420', 'color', 64, 88, COLOURS, 'yuv420p', 1, 30, EDGE),
    ('edge_bottom_444', 'color', 64, 48, COLOURS, 'yuv444p', 1, 50, EDGE),
    ('chroma_420', 'testsrc2', 256, 192, '', 'yuv420p', 2, 25, SCREEN),
    ('default', 'testsrc2', 352, 288, '', 'yuv420p', 2, 30, ''),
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

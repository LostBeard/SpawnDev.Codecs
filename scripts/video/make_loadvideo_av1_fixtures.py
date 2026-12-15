"""Fixtures for VideoLoaderGpu's AV1 paths (ComfyUI LoadVideo -> GetVideoComponents as the reference).

Input: Lore's folder (_DevComms/2026-12-15-1700-Lore-TO-Geordi-av1-loader-fixtures: ComfyUI bef11fc, PyAV 18.1.0; its README has
how each file was made). Output in TestData/LoadVideoAv1: the three ComfyUI-written files, per file <name>.loadvideo-f32.md5 (one MD5
per frame of the float32 H x W x 3 IMAGE bytes; also for the two SVT clips of TestData/Av1Conformance/svt), and the Opus WebM's
audio as float32 (channels x samples, planar) gzipped: comfy_av1_webm_opus.audio-f32.gz.

Usage: python -I make_loadvideo_av1_fixtures.py <Lore's folder> <repo root>
"""
import gzip, hashlib, json, os, shutil, sys

src, repo = sys.argv[1], sys.argv[2]
out = os.path.join(repo, 'SpawnDev.Codecs.Demo.Shared', 'TestData', 'LoadVideoAv1')
os.makedirs(out, exist_ok=True)
for name, ext in (('comfy_av1_webm_opus', 'webm'), ('comfy_av1_mp4_aac', 'mp4'), ('comfy_av1_mp4_10bit', 'mp4')):
    shutil.copyfile(os.path.join(src, f'{name}.{ext}'), os.path.join(out, f'{name}.{ext}'))
for name in ('svt_crf24', 'svt_lossless', 'comfy_av1_webm_opus', 'comfy_av1_mp4_aac', 'comfy_av1_mp4_10bit'):
    meta = json.load(open(os.path.join(src, f'{name}.json')))
    n, h, w, c = meta['image_shape']
    size = h * w * c * 4
    lines = []
    with gzip.open(os.path.join(src, f'{name}.image.f32.gz'), 'rb') as f:
        for _ in range(n):
            lines.append(hashlib.md5(f.read(size)).hexdigest())
    with open(os.path.join(out, f'{name}.loadvideo-f32.md5'), 'w', newline='\n') as f:
        f.write('\n'.join(lines) + '\n')
    print(name, n, 'frames', meta['fps'], 'fps')
shutil.copyfile(os.path.join(src, 'comfy_av1_webm_opus.audio.f32.gz'), os.path.join(out, 'comfy_av1_webm_opus.audio-f32.gz'))

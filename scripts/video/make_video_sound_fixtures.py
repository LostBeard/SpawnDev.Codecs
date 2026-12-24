"""Fixtures for VideoLoaderGpu with VP8 video and with every sound codec that decodes here (SoundLoaderGpu). ffmpeg is used as a black box.
(ffmpeg does not write VP8 into MP4: CodecsTestBase.VideoFileVp8Tests loads the library's own.)

files.tsv, one file a line: name, width, height, frame rate, transfer characteristics (ffprobe), the MD5s of the pictures (ffmpeg's bilinear 16-bit RGB times
float32(1 / 65535), interleaved R, G, B float32), then the sound as ffmpeg plays it: samples a second, channels, samples a channel, and either the MD5 of the interleaved
float32 samples (a codec without loss) or "~" (a codec with loss: <name>.s16.gz has the samples times 32768, rounded). A file whose sound does not decode here has "-" and
ffprobe's packets: count, encoder delay in samples, bytes in all.

Usage: python make_video_sound_fixtures.py <repo root>
"""
import gzip, hashlib, json, os, struct, subprocess, sys, zlib
import numpy as np

out = os.path.join(sys.argv[1], 'SpawnDev.Codecs.Demo.Shared', 'TestData', 'VideoSound')
os.makedirs(out, exist_ok=True)
K = np.float32(1) / np.float32(65535)
W, H, N = 50, 34, 4


def ffmpeg(*args, data=None):
    p = subprocess.run(['ffmpeg', '-y', '-hide_banner', '-v', 'error', *args], input=data, capture_output=True)
    if p.returncode:
        raise Exception(' '.join(args) + '\n' + p.stderr.decode()[:600])
    return p.stdout


def probe(path, *args):
    return json.loads(subprocess.run(['ffprobe', '-v', 'error', *args, '-of', 'json', path], capture_output=True, check=True).stdout)


def sound(rate, channels, samples):
    """A different tone in each channel (so that swapped channels show), a sweep and a little noise."""
    t = np.arange(samples)[:, None] / rate
    tone = 0.25 * np.sin(2 * np.pi * (220 * (1 + np.arange(channels)) * t + 900 * t * t))
    return tone + np.random.default_rng(samples).normal(size=(samples, channels)) * 0.02


VP8 = ['-c:v', 'libvpx', '-crf', '20', '-b:v', '1M', '-threads', '1']
VP9 = ['-c:v', 'libvpx-vp9', '-crf', '30', '-b:v', '0', '-cpu-used', '4', '-threads', '1', '-row-mt', '0']
EXACT, LOSSY, OTHER = 'exact', 'lossy', 'other'
# name, video, samples a second, channels, samples, the sound's encoder, what of it compares; "cut": seconds left out at the start of an encoded sound
files = [
    ('vp8_vorbis.webm', VP8, 48000, 2, 8111, ['libvorbis', '-q:a', '5'], LOSSY, 0),
    ('vp8_vorbis_5.1.mkv', VP8, 48000, 6, 6007, ['libvorbis', '-q:a', '5'], LOSSY, 0),
    ('vp8_vorbis_7.1.mkv', VP8, 44100, 8, 5003, ['libvorbis', '-q:a', '5'], LOSSY, 0),
    ('vp8_vorbis_mono_8k.webm', VP8, 8000, 1, 3001, ['libvorbis', '-q:a', '5'], LOSSY, 0),
    ('vp8_mp3.mkv', VP8, 44100, 2, 9001, ['libmp3lame', '-b:a', '192k'], LOSSY, 0),
    ('vp8_mp3_packed.mkv', VP8, 44100, 2, 4001, ['libmp3lame', '-b:a', '192k'], LOSSY, 0),
    ('vp9_mp3.mp4', VP9, 48000, 1, 9001, ['libmp3lame', '-b:a', '128k'], LOSSY, 0),
    ('vp8_flac_24.mkv', VP8, 48000, 2, 7001, ['flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24'], EXACT, 0),
    ('vp8_flac_cut.mkv', VP8, 44100, 2, 12001, ['flac', '-sample_fmt', 's16', '-frame_size', '1152'], EXACT, 0.1),
    ('vp9_flac.mp4', VP9, 44100, 1, 7001, ['flac', '-sample_fmt', 's16'], EXACT, 0),
    ('vp8_pcm_u8.mkv', VP8, 22050, 1, 3001, ['pcm_u8'], EXACT, 0),
    ('vp8_pcm_s16be.mkv', VP8, 44100, 2, 4001, ['pcm_s16be'], EXACT, 0),
    ('vp8_pcm_s16.mkv', VP8, 44100, 2, 4001, ['pcm_s16le'], EXACT, 0),
    ('vp8_pcm_s24.mkv', VP8, 48000, 3, 2001, ['pcm_s24le'], EXACT, 0),
    ('vp8_pcm_s32.mkv', VP8, 48000, 1, 4001, ['pcm_s32le'], EXACT, 0),
    ('vp8_pcm_f32.mkv', VP8, 48000, 2, 2001, ['pcm_f32le'], EXACT, 0),
    ('vp8_pcm_f64.mkv', VP8, 48000, 1, 4001, ['pcm_f64le'], EXACT, 0),
    ('vp9_pcm_s24be.mp4', VP9, 48000, 2, 2001, ['pcm_s24be'], EXACT, 0),
    ('vp9_pcm_f32.mp4', VP9, 44100, 1, 4001, ['pcm_f32le'], EXACT, 0),
    # more than 65535 Hz: the sample entry has half (a quarter) of the rate, the true one is in the srat box, FLAC's in its STREAMINFO
    ('vp9_pcm_s16_96k.mp4', VP9, 96000, 1, 5001, ['pcm_s16le'], EXACT, 0),
    ('vp9_flac_192k.mp4', VP9, 192000, 2, 6001, ['flac', '-sample_fmt', 's16'], EXACT, 0),
    ('vp8_opus_5.1.mkv', VP8, 48000, 6, 6007, ['libopus', '-b:a', '256k'], LOSSY, 0),
    ('vp9_opus_7.1.mp4', VP9, 48000, 8, 4801, ['libopus', '-b:a', '300k'], LOSSY, 0),
    ('vp8_opus_10_channels.mkv', VP8, 48000, 10, 3001, ['libopus', '-b:a', '320k', '-mapping_family', '255'], LOSSY, 0),
    ('vp8_opus_gain.webm', VP8, 48000, 1, 4001, ['libopus', '-b:a', '64k'], LOSSY, 0),
    ('vp8_opus_matrix.mkv', VP8, 48000, 4, 3001, ['libopus', '-b:a', '200k', '-mapping_family', '255'], LOSSY, 0),
    ('vp8_aac.mkv', VP8, 44100, 2, 9001, ['aac', '-b:a', '96k'], OTHER, 0),
    ('vp8_bt709.webm', VP8 + ['-vf', 'setparams=colorspace=bt709:color_trc=bt709'], 0, 0, 0, None, None, 0),
    ('vp8.ivf', VP8, 0, 0, 0, None, None, 0),
]


class BoolEncoder:
    """RFC 6386 section 7, every bit at even odds."""
    def __init__(self):
        self.value, self.range, self.bits = 0, 255, 0

    def put(self, bit):
        split = 1 + ((self.range - 1) * 128 >> 8)
        if bit:
            self.value += split
            self.range -= split
        else:
            self.range = split
        while self.range < 128:
            self.range <<= 1
            self.value <<= 1
            self.bits += 1

    def done(self):
        # the decoder's first two bytes hold the first 16 bits; the value stands 8 bits wide above the shifts
        pad = -(self.bits + 8) % 8
        return (self.value << pad).to_bytes((self.bits + 8 + pad) // 8, 'big')


def clamping_type_1():
    """A key frame of random modes and coefficients whose header promises that nothing needs clamping: no encoder at hand writes one, and ffmpeg shows it in full range."""
    rng, e = np.random.default_rng(3), BoolEncoder()
    head = [0, 1, 0, 0] + [0] * 6 + [0] * 3 + [0] + [0, 0] + [0, 0, 0, 0, 1, 0, 0] + [0] * 5 + [1]   # colour space, clamping type, segments, filter, level, sharpness, deltas, partitions, quantizer 4, its deltas, refresh
    for b in head + [int(b) for b in rng.integers(0, 2, 12000)]:
        e.put(b)
    first = e.done()
    frame = struct.pack('<I', 1 << 4 | len(first) << 5)[:3] + b'\x9d\x01\x2a' + struct.pack('<HH', 32, 32) + first + rng.integers(0, 256, 6000).astype('u1').tobytes()
    return b'DKIF' + struct.pack('<HH4sHHIII', 0, 32, b'VP80', 32, 32, 24, 1, 1) + bytes(4) + struct.pack('<IQ', len(frame), 0) + frame


def vint(d, at, keep_marker):
    n = 1
    while not d[at] >> (8 - n) & 1:
        n += 1
    v = int.from_bytes(d[at:at + n], 'big')
    return v if keep_marker else v & (1 << 7 * n) - 1, n


def element(id, body):
    return id.to_bytes((id.bit_length() + 7) // 8, 'big') + (len(body) | 1 << 56).to_bytes(8, 'big') + body


def packed(d, stripped):
    """A Matroska file of ffmpeg's again with the frames of track 1 compressed (zlib) and those of track 2 without their first bytes, which are always `stripped`: ContentEncodings,
    as mkvmerge writes them. The index and the seek head go: their positions would be wrong."""
    def encodings(algorithm, settings):
        return element(0x6D80, element(0x6240, element(0x5034, element(0x4254, bytes([algorithm])) + (element(0x4255, settings) if settings else b''))))
    def walk(d):
        out, at = b'', 0
        while at < len(d):
            id, n = vint(d, at, True)
            size, m = vint(d, at + n, False)
            body = d[at + n + m:at + n + m + size]
            at += n + m + size
            if id in (0x114D9B74, 0x1C53BB6B, 0xEC, 0xBF):   # SeekHead, Cues, Void, CRC-32
                continue
            if id in (0x18538067, 0x1654AE6B, 0x1F43B675, 0xA0):   # Segment, Tracks, Cluster, BlockGroup
                body = walk(body)
            elif id == 0xAE:   # TrackEntry: the number comes first
                body += encodings(0, None) if body[:3] == b'\xD7\x81\x01' else encodings(3, stripped)
            elif id in (0xA3, 0xA1):   # SimpleBlock, Block: track, time, flags, one frame
                assert body[3] & 6 == 0
                head, frame = body[:4], body[4:]
                if head[0] == 0x81:
                    frame = zlib.compress(frame, 9)
                else:
                    assert frame.startswith(stripped)
                    frame = frame[len(stripped):]
                body = head + frame
            out += element(id, body)
        return out
    return walk(d)


# Four separate streams made into ambisonics with a matrix (channel mapping family 3, RFC 8486), which ffmpeg does not decode: a column of four factors for each stream.
MATRIX = np.random.default_rng(8).integers(-8000, 8000, (4, 4)).astype('<i2')


def with_matrix(d):
    """A Matroska file of ffmpeg's with MATRIX in its OpusHead in place of the channel mapping."""
    out, at = b'', 0
    while at < len(d):
        id, n = vint(d, at, True)
        size, m = vint(d, at + n, False)
        body = d[at + n + m:at + n + m + size]
        at += n + m + size
        if id in (0x114D9B74, 0x1C53BB6B, 0xEC, 0xBF):   # SeekHead, Cues, Void, CRC-32
            continue
        if id in (0x18538067, 0x1654AE6B, 0xAE):   # Segment, Tracks, TrackEntry
            body = with_matrix(body)
        elif id == 0x63A2 and body[:8] == b'OpusHead':   # CodecPrivate
            assert body[18:] == bytes([255, 4, 0, 0, 1, 2, 3])
            body = body[:18] + bytes([3, 4, 0]) + MATRIX.tobytes()
        out += element(id, body)
    return out


def pictures(path):
    st = probe(path, '-select_streams', 'v', '-show_entries', 'stream=width,height,avg_frame_rate:frame=color_space,color_range,color_transfer', '-read_intervals', '%+#1')
    s, f = st['streams'][0], st['frames'][0]
    w, h = s['width'], s['height']
    raw = ffmpeg('-i', path, '-map', '0:v', '-vf', 'scale=flags=bilinear,format=gbrp16le', '-f', 'rawvideo', '-fps_mode', 'passthrough', 'pipe:1')
    size = w * h * 6
    md5s = []
    for at in range(0, len(raw), size):
        g, b, r = np.frombuffer(raw[at:at + size], dtype='<u2').reshape(3, h, w)
        md5s.append(hashlib.md5((np.stack([r, g, b], axis=2).astype(np.float32) * K).astype('<f4').tobytes()).hexdigest())
    print(f'  {len(md5s)} pictures {w}x{h}', f)
    a, b = (int(x) for x in s['avg_frame_rate'].split('/'))
    if path.endswith('.ivf'):
        a, b = 24, 1   # the pictures are at 0, 42, 83 and 125 ms; ffprobe guesses 289/12 from the whole milliseconds
    return [w, h, 24 if b == 0 else a // b if a % b == 0 else a / b, {None: 2, 'bt709': 1}[f.get('color_transfer')], ','.join(md5s)]


rows = []
video = os.path.join(out, '_v.mkv')
for name, vcodec, rate, channels, samples, encoder, kind, cut in files:
    path = os.path.join(out, name)
    exact = ['-fflags', '+bitexact', '-flags', '+bitexact']
    ffmpeg('-f', 'lavfi', '-i', f'testsrc2=size={W}x{H}:rate=24', '-frames:v', str(N), '-pix_fmt', 'yuv420p', *vcodec, *exact, video)
    if encoder is None:
        ffmpeg('-i', video, '-c', 'copy', *exact, path)
        rows.append([name, *pictures(path)])
        print(name, os.path.getsize(path), 'B')
        continue
    layout = {1: 'mono', 2: 'stereo', 3: '3.0', 4: 'quad', 6: '5.1', 8: '7.1', 10: '5.1.4'}[channels]
    encoded = os.path.join(out, '_a.mkv')
    ending = name[name.rindex('.'):]
    whole = os.path.join(out, '_a' + (ending if ending != '.webm' else '.mkv'))
    ffmpeg('-f', 'f64le', '-ar', str(rate), '-channel_layout', layout, '-i', 'pipe:0', '-c:a', *encoder, *exact, whole, data=sound(rate, channels, samples).astype('<f8').tobytes())
    ffmpeg('-i', video, *(['-ss', str(cut)] if cut else []), '-i', whole, '-map', '0:v', '-map', '1:a', '-c', 'copy', *exact, path)
    os.remove(whole)
    if name == 'vp8_mp3_packed.mkv':
        d = packed(open(path, 'rb').read(), b'\xFF\xFB')
        open(path, 'wb').write(d)
    if name == 'vp8_opus_gain.webm':   # RFC 7845's output gain, here 6 dB; ffmpeg's encoder leaves it 0
        d = bytearray(open(path, 'rb').read())
        at = d.index(b'OpusHead') + 16
        assert d[at:at + 2] == bytes(2)
        d[at:at + 2] = struct.pack('<h', 1536)
        open(path, 'wb').write(d)
    row = [name, *pictures(path)]
    if kind == OTHER:
        p = probe(path, '-select_streams', 'a', '-show_packets', '-show_entries', 'stream=initial_padding:packet=size')
        row += [rate, channels, '-', len(p['packets']), p['streams'][0]['initial_padding'], sum(int(x['size']) for x in p['packets'])]
    else:
        # Opus by libopus, whose sound ours is: ffmpeg's own decoder resamples the SILK part of a frame in another way, up to 0.17 away in hybrid frames
        pcm = np.frombuffer(ffmpeg(*(['-c:a', 'libopus'] if 'libopus' in encoder else []), '-i', path, '-map', '0:a', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1'), dtype='<f4')
        if name == 'vp9_opus_7.1.mp4':   # the last packet's duration says where the sound ends (Encapsulation of Opus in ISOBMFF, 4.4); ffmpeg plays the padding behind it too
            pcm = pcm[:samples * channels]
        if name == 'vp8_opus_matrix.mkv':   # so far the file has the four streams as they are; ffmpeg neither decodes nor copies one with a matrix
            pcm = (pcm.reshape(-1, 4).astype('f8') @ (MATRIX / 32768)).ravel()
            d = with_matrix(open(path, 'rb').read())
            open(path, 'wb').write(d)
        row += [rate, channels, len(pcm) // channels, '~' if kind == LOSSY else hashlib.md5(pcm.tobytes()).hexdigest()]
        if kind == LOSSY:
            with open(os.path.join(out, name + '.s16.gz'), 'wb') as f:
                f.write(gzip.compress(np.clip(np.rint(pcm.astype('f8') * 32768), -32768, 32767).astype('<i2').tobytes(), 9, mtime=0))
        print(name, os.path.getsize(path), 'B', len(pcm) // channels, 'samples of', samples, 'numbers above 1:', int((abs(pcm) > 1).sum()))
    rows.append(row)
os.remove(video)
path = os.path.join(out, 'vp8_clamping_type_1.ivf')
open(path, 'wb').write(clamping_type_1())
rows.append(['vp8_clamping_type_1.ivf', *pictures(path)])
with open(os.path.join(out, 'files.tsv'), 'w', newline='\n') as f:
    for r in rows:
        f.write('\t'.join(str(x) for x in r) + '\n')
print(len(rows), 'files,', sum(os.path.getsize(os.path.join(out, n)) for n in os.listdir(out)), 'B')

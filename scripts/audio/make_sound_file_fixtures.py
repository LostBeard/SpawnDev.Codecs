"""Fixtures for AudioLoaderGpu: sound files of every kind it reads, whole, cut, damaged and chained, and what they play. ffmpeg is used as a black box.

files.tsv, one file a line: name, samples a second, channels, samples a channel, then either the MD5 of the interleaved float32 samples (a codec without loss) or "~" (a codec with loss:
<name>.s16.gz has the samples times 32768, rounded), and how far from those ours may be. A file whose sound does not decode here has "-" and the number of its packets.

Mostly the sound is what ffmpeg plays. Where that is not what the format's specification says, this script takes the specification's part of it, each time with the reason beside it.

Usage: python make_sound_file_fixtures.py <repo root>
"""
import gzip, hashlib, os, struct, subprocess, sys
import numpy as np

out = os.path.join(sys.argv[1], 'SpawnDev.Codecs.Demo.Shared', 'TestData', 'SoundFiles')
os.makedirs(out, exist_ok=True)
os.chdir(out)
EXACT = ['-fflags', '+bitexact', '-flags', '+bitexact']
LAYOUT = {1: 'mono', 2: 'stereo', 4: 'quad', 6: '5.1'}
rows = []


def ffmpeg(*args, data=None):
    p = subprocess.run(['ffmpeg', '-y', '-hide_banner', '-v', 'error', *args], input=data, capture_output=True)
    if p.returncode:
        raise Exception(' '.join(args) + '\n' + p.stderr.decode()[-600:])
    return p.stdout


def sound(rate, channels, samples, seed=0):
    """A different tone in each channel (so that swapped channels show), a sweep and a little noise."""
    t = np.arange(samples)[:, None] / rate
    tone = 0.25 * np.sin(2 * np.pi * (220 * (1 + np.arange(channels)) * t + 900 * t * t))
    return tone + np.random.default_rng(samples + seed).normal(size=(samples, channels)) * 0.02


def encode(name, rate, channels, samples, *encoder, seed=0):
    ffmpeg('-f', 'f64le', '-ar', str(rate), '-channel_layout', LAYOUT[channels], '-i', 'pipe:0', '-c:a', *encoder, *EXACT, name, data=sound(rate, channels, samples, seed).astype('<f8').tobytes())
    return open(name, 'rb').read()


def play(name):
    # Opus by libopus, whose sound ours is: ffmpeg's own decoder resamples the SILK part of a frame in another way
    opus = b'OpusHead' in open(name, 'rb').read(400)
    return np.frombuffer(ffmpeg(*(['-c:a', 'libopus'] if opus else []), '-i', name, '-map', '0:a:0', '-c:a', 'pcm_f32le', '-f', 'f32le', 'pipe:1'), dtype='<f4')


def add(name, rate, channels, data=None, pcm=None, far=None):
    """A file with what it plays: what ffmpeg plays unless pcm says something else. far: how far from it a codec with loss may be."""
    if data is not None:
        open(name, 'wb').write(data)
    if pcm is None:
        pcm = play(name)
    assert len(pcm) % channels == 0, name
    rows.append([name, rate, channels, len(pcm) // channels, '~' if far else hashlib.md5(pcm.astype('<f4').tobytes()).hexdigest(), far or 0])
    if far:
        with open(name + '.s16.gz', 'wb') as f:
            f.write(gzip.compress(np.clip(np.rint(pcm.astype('f8') * 32768), -32768, 32767).astype('<i2').tobytes(), 9, mtime=0))
    print(f'{name:28} {os.path.getsize(name):6} B {len(pcm) // channels:6} samples')
    return pcm


# ---------------------------------------------------------------------------------------------------------------- Ogg
TABLE = []
for i in range(256):
    r = i << 24
    for _ in range(8):
        r = (r << 1 ^ 0x04c11db7) & 0xffffffff if r & 0x80000000 else r << 1
    TABLE.append(r)


def sealed(page):
    page = bytearray(page)
    page[22:26] = bytes(4)
    c = 0
    for x in page:
        c = (c << 8 & 0xffffffff) ^ TABLE[c >> 24 ^ x]
    page[22:26] = struct.pack('<I', c)
    return bytes(page)


def pages(d):
    found, at = [], 0
    while at < len(d):
        n = d[at + 26]
        end = at + 27 + n + sum(d[at + 27:at + 27 + n])
        found.append(d[at:end])
        at = end
    return found


def granule(page):
    return struct.unpack_from('<q', page, 6)[0]


def with_granule(page, value, flags=None):
    return sealed(page[:5] + bytes([page[5] if flags is None else flags]) + struct.pack('<q', value) + page[14:])


def packets_of(found):
    """The sound's packets in pages of ffmpeg's, which ends a page with a packet."""
    packets, part = [], b''
    for page in found[2:]:
        at = 27 + page[26]
        for size in page[27:at]:
            part += page[at:at + size]
            at += size
            if size < 255:
                packets.append(part)
                part = b''
    return packets


def paged(headers, packets, end, segments):
    """Opus packets of 20 ms in pages of so many segments: with few of them the packets go on from page to page. Also which packets have a part in each page."""
    pieces = [(k, packet[at:at + 255]) for k, packet in enumerate(packets) for at in range(0, len(packet) + 1, 255)]
    made, owners, going_on = [], [], 0
    for first in range(0, len(pieces), segments):
        some = pieces[first:first + segments]
        whole = [k for k, piece in some if len(piece) < 255]
        last = first + segments >= len(pieces)
        value = end if last else 960 * (whole[-1] + 1) if whole else -1
        header = b'OggS' + bytes([0, going_on | 4 * last]) + struct.pack('<q', value) + headers[0][14:18] + struct.pack('<I', 2 + len(made)) + bytes(4)
        made.append(sealed(header + bytes([len(some)]) + bytes(len(piece) for _, piece in some) + b''.join(piece for _, piece in some)))
        owners.append({k for k, _ in some})
        going_on = int(len(some[-1][1]) == 255)
    return headers + made, owners


OPUS, VORBIS = 2.5e-4, 1.2e-4
opus = ['libopus', '-b:a', '96k', '-page_duration', '40000']
vorbis = ['libvorbis', '-q:a', '5', '-page_duration', '60000']
flac = ['flac', '-sample_fmt', 's16', '-frame_size', '1152', '-page_duration', '60000']

a = pages(encode('opus_stereo.opus', 48000, 2, 9001, *opus))
whole = add('opus_stereo.opus', 48000, 2, far=OPUS)
assert len(whole) == 2 * 9001 and len(a) == 7, len(a)
encode('opus_5.1.opus', 48000, 6, 4801, 'libopus', '-b:a', '256k')
add('opus_5.1.opus', 48000, 6, far=OPUS)
encode('opus_one_page.opus', 48000, 1, 3001, 'libopus', '-b:a', '48k')
add('opus_one_page.opus', 48000, 1, far=OPUS)
b = pages(encode('_b.opus', 48000, 2, 5003, *opus, seed=5))
# ffmpeg goes on at the new link with the decoder's state of the old one, and its sound is wrong for as long as that lasts; a link is a stream of its own (RFC 7845)
add('opus_chain.opus', 48000, 2, b''.join(a + b), np.concatenate([whole, play('_b.opus')]), OPUS)
assert rows[-1][3] == 9001 + 5003
add('opus_start_cut.opus', 48000, 2, b''.join(a[:2] + a[4:]), far=OPUS)
add('opus_end_cut.opus', 48000, 2, b''.join(a)[:-100], far=OPUS)
damaged = bytearray(a[3])
damaged[60] ^= 0x55
add('opus_page_damaged.opus', 48000, 2, b''.join(a[:3] + [bytes(damaged)] + a[4:]), far=OPUS)
add('opus_no_end_flag.opus', 48000, 2, b''.join(a[:-1] + [with_granule(a[-1], granule(a[-1]), 0)]), far=OPUS)
head = bytearray(a[0])
at = head.index(b'OpusHead') + 16
head[at:at + 2] = struct.pack('<h', -1536)
add('opus_gain.opus', 48000, 2, b''.join([sealed(head)] + a[1:]), far=OPUS)
# ffmpeg does not find the format behind other data: what plays is the sound without it
add('opus_other_data.ogg', 48000, 2, b'other data ' * 9 + b''.join(a[:3]) + b'and OggS between ' + b''.join(a[3:]) + b'TAG' + bytes(125), pcm=whole, far=OPUS)
m = pages(encode('_s.opus', 48000, 2, 9001, 'libopus', '-b:a', '400k'))
packets, end = packets_of(m), granule(m[-1])
file, owners = paged(m[:2], packets, end, 4)
assert len(packets) == 10 and any(granule(p) == -1 for p in file) and file[7][5] & 1 and file[8][5] & 1
add('opus_split_packets.opus', 48000, 2, b''.join(file), play('_s.opus'), OPUS)
# without a page neither of the packets that lie partly in it is whole (RFC 3533); ffmpeg puts the beginning of the one and the end of the other together
rest = [p for k, p in enumerate(packets) if k not in owners[5]]
open('_r.opus', 'wb').write(b''.join(paged(m[:2], rest, end - 960 * (len(packets) - len(rest)), 200)[0]))
add('opus_split_missing.opus', 48000, 2, b''.join(file[:7] + file[8:]), play('_r.opus'), OPUS)
# four separate streams made into ambisonics with a matrix (channel mapping family 3, RFC 8486), which ffmpeg does not decode: a column of four factors for each stream
encode('_m.opus', 48000, 4, 3001, 'libopus', '-b:a', '200k', '-mapping_family', '255')
matrix = np.random.default_rng(8).integers(-8000, 8000, (4, 4)).astype('<i2')
m = pages(open('_m.opus', 'rb').read())
body = m[0][28:]
assert body[:8] == b'OpusHead' and body[18:] == bytes([255, 4, 0, 0, 1, 2, 3])
body = body[:18] + bytes([3, 4, 0]) + matrix.tobytes()
add('opus_matrix.opus', 48000, 4, b''.join([sealed(m[0][:27] + bytes([len(body)]) + body)] + m[1:]), (play('_m.opus').reshape(-1, 4).astype('f8') @ (matrix / 32768)).ravel(), OPUS)

a = pages(encode('vorbis_stereo.ogg', 44100, 2, 9001, *vorbis))
whole = add('vorbis_stereo.ogg', 44100, 2, far=VORBIS)
assert len(whole) == 2 * 9001 and len(a) > 5, len(a)
encode('vorbis_5.1.ogg', 48000, 6, 6007, 'libvorbis', '-q:a', '5', '-page_duration', '60000')
add('vorbis_5.1.ogg', 48000, 6, far=VORBIS)
b = pages(encode('_b.ogg', 44100, 2, 6007, *vorbis, seed=5))
# at the new link ffmpeg's decoder plays 128 samples more, made of the end of the first link and the beginning of the second; by the specification a link's first packet plays nothing
add('vorbis_chain.ogg', 44100, 2, b''.join(a + b), np.concatenate([whole, play('_b.ogg')]), VORBIS)
assert rows[-1][3] == 9001 + 6007
encode('vorbis_one_page.ogg', 44100, 1, 3001, 'libvorbis', '-q:a', '5')
# ffmpeg plays the padding too; the page's granule says where the sound ends
played = play('vorbis_one_page.ogg')
assert len(played) > 3001
add('vorbis_one_page.ogg', 44100, 1, pcm=played[:3001], far=VORBIS)
# the first page's granule is less than its packets hold: what they have more lies before the beginning (Vorbis I, A.2). ffmpeg plays it.
add('vorbis_before_start.ogg', 44100, 2, b''.join(a[:2] + [with_granule(p, granule(p) - 1000) for p in a[2:]]), whole[2 * 1000:], VORBIS)
add('vorbis_start_cut.ogg', 44100, 2, b''.join(a[:2] + a[4:]), far=VORBIS)
long = pages(encode('_l.ogg', 48000, 2, 12001, 'libvorbis', '-q:a', '10', '-page_duration', '90000'))
add('vorbis_page_missing.ogg', 48000, 2, b''.join(long[:3] + long[4:]), far=VORBIS)
ffmpeg('-i', 'vorbis_stereo.ogg', '-i', 'opus_stereo.opus', '-map', '0', '-map', '1', '-c', 'copy', '-page_duration', '60000', *EXACT, 'two_streams.ogg')
add('two_streams.ogg', 44100, 2, pcm=whole, far=VORBIS)

a = pages(encode('flac.oga', 48000, 2, 9001, *flac))
whole = add('flac.oga', 48000, 2)
b = pages(encode('_b.oga', 48000, 2, 5003, *flac, seed=5))
add('flac_chain.oga', 48000, 2, b''.join(a + b))
assert rows[-1][3] == 9001 + 5003
# FLAC's frames have their numbers: three are missing, and in their place is silence as libFLAC has it, so that the rest keeps its time. ffmpeg leaves them out.
silent = whole.copy()
silent[2 * 3456:2 * 6912] = 0
add('flac_page_missing.oga', 48000, 2, b''.join(a[:3] + a[4:]), silent)
b = pages(encode('_c.oga', 48000, 1, 5003, *flac))
open('flac_chain_differs.oga', 'wb').write(b''.join(a + b))   # refused: two numbers of channels

# ------------------------------------------------------------------------------------------------- MP3, FLAC, containers
MP3 = 5e-4
encode('mp3.mp3', 44100, 2, 5001, 'libmp3lame', '-b:a', '128k')
add('mp3.mp3', 44100, 2, far=MP3)
encode('mp3_no_info.mp3', 48000, 1, 5001, 'libmp3lame', '-b:a', '64k', '-write_xing', '0', '-id3v2_version', '0')
add('mp3_no_info.mp3', 48000, 1, far=MP3)
encode('mp3_id3.mp3', 44100, 1, 5001, 'libmp3lame', '-b:a', '64k', '-metadata', 'title=A title', '-write_id3v1', '1')
# a tag of 128 bytes behind so short a file, and ffmpeg takes it for two in a row: then the Info frame's padding plays too
add('mp3_id3.mp3', 44100, 1, pcm=play('mp3_id3.mp3')[:5001], far=MP3)
encode('mp3_in.wav', 44100, 2, 5001, 'libmp3lame', '-b:a', '128k')
add('mp3_in.wav', 44100, 2, far=MP3)
d = encode('flac_24.flac', 96000, 2, 5001, 'flac', '-sample_fmt', 's32', '-bits_per_raw_sample', '24')
whole = add('flac_24.flac', 96000, 2)
add('flac_id3.flac', 96000, 2, b'ID3\x04\x00\x00\x00\x00\x01\x05' + bytes(133) + d, whole)
encode('sound.webm', 48000, 2, 5001, 'libopus', '-b:a', '96k')
add('sound.webm', 48000, 2, far=OPUS)
encode('sound.mka', 44100, 2, 5001, 'libvorbis', '-q:a', '5')
add('sound.mka', 44100, 2, far=VORBIS)
encode('sound.mp4', 44100, 2, 5001, 'flac', '-sample_fmt', 's16')
add('sound.mp4', 44100, 2)
encode('aac.m4a', 44100, 2, 5001, 'aac', '-b:a', '96k')
count = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', 'aac.m4a'], capture_output=True, check=True).stdout
rows.append(['aac.m4a', 44100, 2, int(count), '-', 0])

# ----------------------------------------------------------------------------------------------- samples without compression
for name, codec, channels in (('wav_u8.wav', 'pcm_u8', 1), ('wav_s16_5.1.wav', 'pcm_s16le', 6), ('wav_s24.wav', 'pcm_s24le', 2), ('wav_s32.wav', 'pcm_s32le', 2), ('wav_f32.wav', 'pcm_f32le', 2),
                              ('wav_f64.wav', 'pcm_f64le', 1), ('wave64.w64', 'pcm_s16le', 2), ('aiff_s8.aiff', 'pcm_s8', 1), ('aiff_s16.aiff', 'pcm_s16be', 2), ('aiff_s24.aiff', 'pcm_s24be', 2),
                              ('aiff_s32.aiff', 'pcm_s32be', 1), ('aifc_sowt.aifc', 'pcm_s16le', 2), ('aifc_f32.aifc', 'pcm_f32be', 2), ('aifc_f64.aifc', 'pcm_f64be', 1), ('aifc_alaw.aifc', 'pcm_alaw', 1),
                              ('au_s16.au', 'pcm_s16be', 2), ('au_s24.au', 'pcm_s24be', 1), ('au_f32.au', 'pcm_f32be', 1), ('au_f64.au', 'pcm_f64be', 1), ('au_mulaw.au', 'pcm_mulaw', 2)):
    encode(name, 44100, channels, 701, codec, *(['-f', 'aiff'] if '.aif' in name else []))
    add(name, 44100, channels)


def chunk(id, body, end='<'):
    return id + struct.pack(end + 'I', len(body)) + body + bytes(len(body) & 1)


def form(tag, channels, align, bits, end='<', more=b''):
    return struct.pack(end + 'HHIIHH', tag, channels, 44100, 44100 * align, align, bits) + more


def riff(*chunks, id=b'RIFF', end='<'):
    body = b'WAVE' + b''.join(chunks)
    return id + struct.pack(end + 'I', len(body)) + body


s16 = np.rint(sound(44100, 2, 301) * 32767).astype('<i2').tobytes()
f16 = chunk(b'fmt ', form(1, 2, 4, 16))
codes = bytes(range(256)) * 2
add('wav_alaw.wav', 44100, 2, riff(chunk(b'fmt ', form(6, 2, 2, 8)), chunk(b'data', codes)))
add('wav_mulaw.wav', 44100, 2, riff(chunk(b'fmt ', form(7, 2, 2, 8)), chunk(b'data', codes)))
rng = np.random.default_rng(4)
wide = np.concatenate([rng.integers(-2 ** 63, 2 ** 63, 400, dtype='i8') >> rng.integers(0, 64, 400), np.array([0, 1, -1, 2 ** 63 - 1, -2 ** 63, 2 ** 24 + 1, 2 ** 24 + 3, (2 ** 24 + 1) << 32, ((2 ** 24 + 1) << 32) + 1, -(2 ** 40 + 2 ** 16)], dtype='i8')])
add('wav_s64.wav', 44100, 1, riff(chunk(b'fmt ', form(1, 1, 8, 64)), chunk(b'data', wide.astype('<i8').tobytes())))
add('wav_20_bits.wav', 44100, 2, riff(chunk(b'fmt ', form(1, 2, 6, 20)), chunk(b'data', (s16 * 2)[:1800])))
add('wav_cool_edit.wav', 44100, 2, riff(chunk(b'fmt ', form(1, 2, 8, 24)), chunk(b'data', (sound(44100, 2, 201) * 2 ** 23).astype('<f4').tobytes())))
# 24 valid bits at the top of 32, as Microsoft describes it; ffmpeg takes the integers for floats
i24 = (np.rint(sound(44100, 2, 201) * (2 ** 23 - 1)).astype('<i4') << 8).ravel()
extensible = struct.pack('<HHIH', 22, 24, 3, 1) + bytes.fromhex('000000001000800000aa00389b71')
add('wav_24_in_32.wav', 44100, 2, riff(chunk(b'fmt ', form(0xFFFE, 2, 8, 32, more=extensible)), chunk(b'data', i24.tobytes())), i24.astype('f4') / np.float32(2 ** 31))
add('wav_other_chunks.wav', 44100, 2, riff(chunk(b'JUNK', b'abc'), f16, chunk(b'LIST', b'INFOISFT\5\0\0\0abcd\0'), chunk(b'data', s16), chunk(b'data', s16)))
add('wav_data_first.wav', 44100, 2, riff(chunk(b'data', s16), f16))
add('wav_size_0.wav', 44100, 2, riff(f16, b'data' + bytes(4) + s16))
add('wav_cut.wav', 44100, 2, riff(f16, b'data' + struct.pack('<I', 5000) + s16[:-3]))
add('wav_big_endian.wav', 44100, 2, riff(chunk(b'fmt ', form(1, 2, 4, 16, '>'), '>'), chunk(b'data', s16, '>'), id=b'RIFX', end='>'), np.frombuffer(s16, '>i2').astype('f4') / 32768)   # ffmpeg reads the samples of RIFX little-endian
size64 = chunk(b'ds64', struct.pack('<QQQI', 0, len(s16), len(s16) // 4, 0))
add('rf64.wav', 44100, 2, riff(size64, f16, b'data' + b'\xff' * 4 + s16 + chunk(b'LIST', b'INFO'), id=b'RF64'))


def aiff(kind, bits, data, offset=0):
    common = struct.pack('>hIh', 2, len(data) * 8 // bits // 2, bits) + struct.pack('>HQ', 16383 + 15, 44100 << 48) + kind + b'\0\0'
    chunks = chunk(b'FVER', struct.pack('>I', 0xA2805140), '>') + chunk(b'COMM', common, '>') + chunk(b'SSND', struct.pack('>II', offset, 0) + bytes(offset) + data, '>')
    return b'FORM' + struct.pack('>I', 4 + len(chunks)) + b'AIFC' + chunks


add('aifc_offset.aifc', 44100, 2, aiff(b'NONE', 16, s16, 6))
# 24 bits, the lowest byte first: ffmpeg does not know it in AIFF
i24 = np.frombuffer((s16 * 3)[:3 * 1200], 'u1').reshape(-1, 3).astype('i4')
add('aifc_42ni.aifc', 44100, 2, aiff(b'42ni', 24, (s16 * 3)[:3 * 1200]), ((i24[:, 0] << 8 | i24[:, 1] << 16 | i24[:, 2] << 24).astype('i4') / 2 ** 31).astype('f4'))

# --------------------------------------------------------------------------------------------------------------- ADPCM
# The descriptions' decoders. Where ffmpeg plays a file at all they give its samples; the rest is theirs alone.
STEPS = [7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
         494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
         10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767]
CHANGE = {4: [-1, -1, -1, -1, 2, 4, 6, 8], 3: [-1, -1, 1, 2]}
FACTORS = [230, 230, 230, 230, 307, 409, 512, 614, 768, 614, 512, 409, 307, 230, 230, 230]
SEVEN = [(256, 0), (512, -256), (0, 0), (192, 64), (240, 0), (460, -208), (392, -232)]


def limited(v):
    return max(-32768, min(32767, v))


def ima_step(p, i, code, bits):
    d = (STEPS[i] >> bits - 1) + sum(STEPS[i] >> k for k in range(bits - 1) if code >> bits - 2 - k & 1)
    return limited(p - d if code >> bits - 1 else p + d), max(0, min(88, i + CHANGE[bits][code & (1 << bits - 1) - 1]))


def blocks_of(data, align, channels, decode):
    parts = [np.array([decode(data[at:at + align], c) for c in range(channels)]).T for at in range(0, len(data), align)]
    return (np.concatenate(parts).ravel() / 32768).astype('f4')


def ima_samples(data, align, channels, bits=4):
    words, turn = (3, 32) if bits == 3 else (1, 8)

    def decode(b, c):
        p, i = struct.unpack_from('<hB', b, 4 * c)
        found, size = [p], 4 * words * channels
        for at in range(4 * channels, len(b) - size + 1, size):
            v = int.from_bytes(b''.join(b[at + 4 * (channels * w + c):][:4] for w in range(words)), 'little')
            for n in range(turn):
                p, i = ima_step(p, i, v >> bits * n & (1 << bits) - 1, bits)
                found.append(p)
        return found
    return blocks_of(data, align, channels, decode)


def ms_samples(data, align, channels, pairs):
    def decode(b, c):
        (a1, a2), (step, one, two) = pairs[b[c]], (struct.unpack_from('<h', b, channels + 2 * (channels * k + c))[0] for k in range(3))
        found = [two, one]
        codes = [n for x in b[7 * channels:] for n in (x >> 4, x & 15)]
        for code in codes[:len(codes) // channels * channels][c::channels]:
            v = limited(int((one * a1 + two * a2) / 256) + (code - 16 if code & 8 else code) * step)
            step, one, two = max(16, FACTORS[code] * step >> 8), v, one
            found.append(v)
        return found
    return blocks_of(data, align, channels, decode)


def adpcm_format(tag, channels, align, bits, pairs=()):
    per = (align - 7 * channels) * 2 // channels + 2 if tag == 2 else (align - 4 * channels) * 8 // (bits * channels) + 1
    more = struct.pack('<H', per) + (struct.pack('<H', len(pairs)) + b''.join(struct.pack('<hh', *p) for p in pairs) if tag == 2 else b'')
    return chunk(b'fmt ', struct.pack('<HHIIHHH', tag, channels, 44100, 44100 * align // per, align, bits, len(more)) + more)


def any_blocks(count, channels, align, kinds=None):
    """Blocks of any codes behind headers that can be."""
    made = b''
    for k in range(count):
        if kinds:
            head = bytes(kinds[(k + c) % len(kinds)] for c in range(channels))
            head += b''.join(struct.pack('<h', int(v)) for v in [*rng.integers(16, 300, channels), *rng.integers(-9000, 9000, 2 * channels)])
        else:
            head = b''.join(struct.pack('<hBB', int(rng.integers(-9000, 9000)), int(rng.integers(0, 89)), 0) for _ in range(channels))
        made += head + rng.integers(0, 256, align - len(head), dtype='u1').tobytes()
    return made


def wav_parts(d):
    at, found = 12, {}
    while at + 8 <= len(d):
        size = struct.unpack_from('<I', d, at + 4)[0]
        found.setdefault(d[at:at + 4], d[at + 8:at + 8 + size])
        at += 8 + size + (size & 1)
    return found


def same(a, b, name):
    assert len(a) == len(b) and (a == b).all(), name
    return a


# ffmpeg's encoders; it plays what fills the last block too, the fact chunk says 1501 samples
for name, codec in (('wav_ms.wav', 'adpcm_ms'), ('wav_ima.wav', 'adpcm_ima_wav')):
    parts = wav_parts(encode(name, 44100, 2, 1501, codec, '-block_size', '256'))
    assert struct.unpack('<I', parts[b'fact'])[0] == 1501
    played = same(play(name), ms_samples(parts[b'data'], 256, 2, SEVEN) if 'ms' in name else ima_samples(parts[b'data'], 256, 2), name)
    assert len(played) > 2 * 1501
    add(name, 44100, 2, pcm=played[:2 * 1501])
# all seven pairs of coefficients; a last block that is cut off behind 41 bytes
data = any_blocks(8, 1, 128, range(7))[:7 * 128 + 41]
open('wav_ms_pairs.wav', 'wb').write(riff(adpcm_format(2, 1, 128, 4, SEVEN), chunk(b'data', data)))
add('wav_ms_pairs.wav', 44100, 1, pcm=same(play('wav_ms_pairs.wav'), ms_samples(data, 128, 1, SEVEN), 'pairs'))
# pairs of the file's own, which ffmpeg does not take
own = SEVEN + [(300, -77), (-120, 90)]
data = any_blocks(9, 3, 129, range(9))
add('wav_ms_own_pairs.wav', 44100, 3, riff(adpcm_format(2, 3, 129, 4, own), chunk(b'data', data)), ms_samples(data, 129, 3, own))
data = any_blocks(4, 1, 128)[:3 * 128 + 47]
open('wav_ima_cut.wav', 'wb').write(riff(adpcm_format(0x11, 1, 128, 4), b'data' + struct.pack('<I', 4 * 128) + data))
add('wav_ima_cut.wav', 44100, 1, pcm=same(play('wav_ima_cut.wav'), ima_samples(data, 128, 1), 'cut'))
data = any_blocks(4, 2, 8 + 24 * 6)
open('wav_ima_3_bits.wav', 'wb').write(riff(adpcm_format(0x11, 2, 8 + 24 * 6, 3), chunk(b'data', data)))
add('wav_ima_3_bits.wav', 44100, 2, pcm=same(play('wav_ima_3_bits.wav'), ima_samples(data, 8 + 24 * 6, 2, 3), '3 bits'))
# ffmpeg takes one or two channels only
data = any_blocks(4, 4, 16 + 16 * 7)
add('wav_ima_4_channels.wav', 44100, 4, riff(adpcm_format(0x11, 4, 16 + 16 * 7, 4), chunk(b'data', data)), ima_samples(data, 16 + 16 * 7, 4))
ffmpeg('-i', 'wav_ima.wav', '-c', 'copy', *EXACT, 'adpcm.mka')
add('adpcm.mka', 44100, 2)
# louder than full scale, so that the packets' chain meets the limits
ffmpeg('-f', 'f64le', '-ar', '44100', '-channel_layout', 'stereo', '-i', 'pipe:0', '-c:a', 'adpcm_ima_qt', *EXACT, '-f', 'aiff', 'aifc_ima4.aifc', data=(sound(44100, 2, 2001) * 5).astype('<f8').tobytes())
assert abs(add('aifc_ima4.aifc', 44100, 2)).max() > 0.99


# ----------------------------------------------------------------------------------------------------------------- CAF
def caf(kind, data, channels, per, frames, bits, rate=44100, flags=0, cookie=None, table=None, size=None):
    def part(id, body, size=None):
        return id + struct.pack('>q', len(body) if size is None else size) + body
    d = b'caff\0\1\0\0' + part(b'desc', struct.pack('>d4sIIIII', rate, kind, flags, per, frames, channels, bits))
    if cookie:
        d += part(b'kuki', cookie)
    return d + part(b'data', bytes(4) + data, size) + (part(b'pakt', table) if table else b'')


for name, codec, channels in (('caf_s8.caf', 'pcm_s8', 1), ('caf_s16be.caf', 'pcm_s16be', 2), ('caf_s24le.caf', 'pcm_s24le', 2), ('caf_s32be.caf', 'pcm_s32be', 1), ('caf_f32le.caf', 'pcm_f32le', 2),
                              ('caf_f64be.caf', 'pcm_f64be', 1), ('caf_alaw.caf', 'pcm_alaw', 2), ('caf_mulaw.caf', 'pcm_mulaw', 1)):
    encode(name, 44100, channels, 701, codec)
    add(name, 44100, channels)
add('caf_no_size.caf', 44100, 2, caf(b'lpcm', s16, 2, 4, 1, 16, flags=2, size=-1))   # -1: up to the end of the file
encode('caf_ima4.caf', 44100, 2, 1501, 'adpcm_ima_qt')
add('caf_ima4.caf', 44100, 2)
assert rows[-1][3] == 1501
# any codes, behind headers that follow from the packet before, are a little off, or say something else: when does a packet go on from the last sample, and when from its header?
data, p, i = b'', 1000, 30
for k in range(60):
    off, other = [0, 0, 128, -128, 256, 0][k % 6], int(k % 6 == 5)
    said = (p & ~127) + off
    said = max(-32768, min(32640, said))
    number = max(0, min(88, i - other))
    codes = rng.integers(0, 256, 32, dtype='u1') & (0xFF if k % 4 else 0xBB)
    data += struct.pack('>H', said & 0xFF80 | number) + codes.tobytes()
    p, i = p if number == i and -128 < p - said < 128 else said, number
    for x in codes:
        for code in (int(x) & 15, int(x) >> 4):
            p, i = ima_step(p, i, code, 4)
add('caf_ima4_headers.caf', 44100, 1, caf(b'ima4', data, 1, 34, 64, 0))
encode('caf_mp3.caf', 44100, 2, 5001, 'libmp3lame', '-b:a', '128k')
add('caf_mp3.caf', 44100, 2, far=MP3)
encode('caf_flac.caf', 48000, 2, 5001, 'flac', '-sample_fmt', 's16', '-frame_size', '1152')
add('caf_flac.caf', 48000, 2)
encode('caf_alac.caf', 44100, 2, 5001, 'alac')
rows.append(['caf_alac.caf', 44100, 2, 2, '-', 0])


def number(v):
    return (bytes([v >> 7 | 0x80]) if v > 127 else b'') + bytes([v & 127])


# ffmpeg writes no Opus into CAF
m = pages(open('opus_stereo.opus', 'rb').read())
packets, skip = packets_of(m), struct.unpack_from('<H', m[0], m[0].index(b'OpusHead') + 10)[0]
table = struct.pack('>qqii', len(packets), 9001, skip, 960 * len(packets) - 9001 - skip) + b''.join(number(len(p)) for p in packets)
add('caf_opus.caf', 48000, 2, caf(b'opus', b''.join(packets), 2, 0, 960, 0, rate=48000, table=table), play('opus_stereo.opus'), OPUS)

# --------------------------------------------------------------------------------- FLAC in Ogg before FLAC 1.1.1, and ADTS
encode('_o.flac', 48000, 2, 5003, 'flac', '-sample_fmt', 's16', '-frame_size', '1152')
d = open('_o.flac', 'rb').read()
at, old = 4, [d[:4]]
while True:
    size = int.from_bytes(d[at + 1:at + 4], 'big')
    old.append(d[at:at + 4 + size])
    at += 4 + size
    if old[-1][0] & 0x80:
        break
new = pages(encode('_o.oga', 48000, 2, 5003, *flac))
frames = packets_of(new)
frames = [p for p in frames if p[0] == 0xFF]
assert b''.join(frames) == d[at:]
made = []
for k, p in enumerate(old + frames):
    lacing = [255] * (len(p) // 255) + [len(p) % 255]
    assert len(lacing) < 256
    value = 0 if k < len(old) else min(5003, 1152 * (k - len(old) + 1))
    made.append(sealed(b'OggS' + bytes([0, 2 if k == 0 else 4 if k == len(old + frames) - 1 else 0]) + struct.pack('<qII', value, 77, k) + bytes(4) + bytes([len(lacing)]) + bytes(lacing) + p))
add('flac_before_1.1.1.oga', 48000, 2, b''.join(made), play('_o.flac'))
encode('aac.aac', 44100, 2, 5001, 'aac', '-b:a', '96k')
count = subprocess.run(['ffprobe', '-v', 'error', '-count_packets', '-show_entries', 'stream=nb_read_packets', '-of', 'csv=p=0', 'aac.aac'], capture_output=True, check=True).stdout
rows.append(['aac.aac', 44100, 2, int(count), '-', 0])

for name in os.listdir('.'):
    if name.startswith('_'):
        os.remove(name)
with open('files.tsv', 'w', newline='\n') as f:
    for r in rows:
        f.write('\t'.join(str(x) for x in r) + '\n')
print(len(rows), 'files,', sum(r[4] not in '~-' for r in rows), 'without loss,', sum(os.path.getsize(n) for n in os.listdir('.')), 'B')

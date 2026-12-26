"""Reference decoders of the telephones' codecs, and the fixtures that TelephoneDecoderGpu is tested with.

    py -3.13 scripts/audio/make_telephone_fixtures.py write        writes SpawnDev.Codecs.Demo.Shared/TestData/Telephone/telephone.tsv (needs ffmpeg with libgsm)
    py -3.13 scripts/audio/make_telephone_fixtures.py check <dir>  G.726 against the ITU's test sequences (rn16fa.i, rn16fa.o ...: github.com/openitu/STL, src/g726/test_data;
                                                                   their licence is the ITU's own, so they are not in this repository)

The decoders here are written from the ITU's and ETSI's descriptions with the help of Sun's G.72x sources (free for unrestricted use), libgsm (TU Berlin, free if its notice stays) and WebRTC's
G.722 decoder (public domain contributions). ffmpeg is used as a black box: it writes the streams, and what it plays is compared. Its G.726 differs from the ITU's in the last bits.
The ADPCM of Dialogic, Creative, Duck and the Xbox, which ffmpeg does not write, is written here. Where Duck's and the Xbox's round otherwise than in ffmpeg: see AdpcmDecoderGpu.cs.

telephone.tsv has three kinds of lines:
    file  <name> <Hz> <channels> <samples of each channel> <sha256 of the 16-bit samples, 32 digits> <the file, base64>
    blocks ...                                                                                          as file: ADPCM in blocks, which needs no kernels for long streams
    codes <kind> <bits> <channels> <bytes> <seed> <samples of each channel> <sha256>                   random codes, made by the test itself (a linear congruential generator)
"""
import base64, hashlib, os, struct, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "SpawnDev.Codecs.Demo.Shared", "TestData", "Telephone")


def limited(v): return max(-32768, min(32767, v))
def wrapped(v): return ((v + 32768) & 0xFFFF) - 32768


# ---- G.726: by code the logarithm of the difference, how the step follows it, how fast
G726 = {
    2: ([116, 365, 365, 116], [-704, 14048, 14048, -704], [0, 0xE00, 0xE00, 0]),
    3: ([-2048, 135, 273, 373, 373, 273, 135, -2048], [-128, 960, 4384, 18624, 18624, 4384, 960, -128], [0, 0x200, 0x400, 0xE00, 0xE00, 0x400, 0x200, 0]),
    4: ([-2048, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, -2048],
        [32 * v for v in (-12, 18, 41, 64, 112, 198, 355, 1122, 1122, 355, 198, 112, 64, 41, 18, -12)],
        [0, 0, 0, 0x200, 0x200, 0x200, 0x600, 0xE00, 0xE00, 0x600, 0x200, 0x200, 0x200, 0, 0, 0]),
    5: ([-2048, -66, 28, 104, 169, 224, 274, 318, 358, 395, 429, 459, 488, 514, 539, 566, 566, 539, 514, 488, 459, 429, 395, 358, 318, 274, 224, 169, 104, 28, -66, -2048],
        [448, 448, 768, 1248, 1280, 1312, 1856, 3200, 4512, 5728, 7008, 8960, 11456, 14080, 16928, 22272, 22272, 16928, 14080, 11456, 8960, 7008, 5728, 4512, 3200, 1856, 1312, 1280, 1248,
         768, 448, 448],
        [0, 0, 0, 0, 0, 0x200, 0x200, 0x200, 0x200, 0x200, 0x400, 0x600, 0x800, 0xA00, 0xC00, 0xC00, 0xC00, 0xC00, 0xA00, 0x800, 0x600, 0x400, 0x200, 0x200, 0x200, 0x200, 0x200,
         0, 0, 0, 0, 0]),
}


def product(coefficient, stored):
    size = coefficient if coefficient > 0 else -coefficient & 0x1FFF
    e = size.bit_length() - 6
    m = 32 if size == 0 else (size >> e if e >= 0 else size << -e)
    shift = e + (stored >> 6 & 15) - 13
    p = (m * (stored & 63) + 0x30) >> 4
    p = (p << shift) & 0x7FFF if shift >= 0 else p >> -shift
    return -p if (coefficient ^ stored) < 0 else p


def floating(size, negative):
    e = size.bit_length()
    return ((e << 6) + ((size << 6) >> e) if size else 32) - (0x400 if negative else 0)


def g726(codes, bits, trace=None):
    """The samples of 14 bits times 4, not limited to 16 bits."""
    logs, follow, pace = G726[bits]
    slow, fast, shortly, longer, speed, tone = 34816, 544, 0, 0, 0, 0
    a, b, signs, dq, sr, out = [0, 0], [0] * 6, [0, 0], [32] * 6, [32, 32], []
    for c in codes:
        zeros = sum(product(b[i] >> 2, dq[i]) for i in range(6))
        foretold = wrapped(zeros + product(a[1] >> 2, sr[1]) + product(a[0] >> 2, sr[0])) >> 1
        zeros = wrapped(zeros) >> 1
        if speed >= 256: step = fast
        else:
            step = slow >> 6; apart = fast - step; w = speed >> 2
            step += (apart * w) >> 6 if apart > 0 else ((apart * w + 63) >> 6 if apart < 0 else 0)
        negative = c >> (bits - 1) & 1
        log = logs[c] + (step >> 2)
        size = 0 if log < 0 else ((128 + (log & 127)) << 7) >> (14 - (log >> 7 & 15))
        s = wrapped(foretold - size if negative else foretold + size)
        rest = wrapped(s + zeros - foretold)
        out.append(s * 4)
        if trace is not None: trace.append((s, foretold, step, c))
        whole = slow >> 15
        limit = 31 << 10 if whole > 9 else (32 + (slow >> 10 & 31)) << whole
        leap = tone and size > (limit + (limit >> 1)) >> 1
        fast = max(544, min(5120, step + ((follow[c] - step) >> 5)))
        slow += fast + (-slow >> 6)
        sign = 1 if rest < 0 else 0
        if leap: a, b, a2 = [0, 0], [0] * 6, 0
        else:
            turned = sign ^ signs[0]
            a2 = a[1] - (a[1] >> 7)
            if rest:
                lean = a[0] if turned else -a[0]
                a2 += -256 if lean < -8191 else (255 if lean > 8191 else lean >> 5)
                a2 = max(-12288, min(12288, a2 - 128 if sign ^ signs[1] else a2 + 128))
            a1 = a[0] - (a[0] >> 8)
            if rest: a1 += -192 if turned else 192
            a = [max(a2 - 15360, min(15360 - a2, a1)), a2]
            for i in range(6):
                b[i] -= b[i] >> (9 if bits == 5 else 8)
                if size: b[i] += 128 if bool(negative) == (dq[i] < 0) else -128
                b[i] = wrapped(b[i])
        dq = [floating(size, negative)] + dq[:5]
        sr = [floating(abs(s), s < 0) if s > -32768 else -992, sr[0]]
        signs = [sign, signs[0]]
        tone = 0 if leap else (1 if a2 < -11776 else 0)
        shortly += (pace[c] - shortly) >> 5
        longer += ((pace[c] << 2) - longer) >> 7
        if leap: speed = 256
        elif step < 1536 or tone or abs((shortly << 2) - longer) >= longer >> 3: speed += (0x200 - speed) >> 4
        else: speed += -speed >> 4
    return out


def codes_of(data, bits, high_first):
    n, count = int.from_bytes(data, "big" if high_first else "little"), len(data) * 8 // bits
    text = n.to_bytes(len(data), "big" if high_first else "little")
    b = np.unpackbits(np.frombuffer(text, np.uint8), bitorder="big" if high_first else "little")[:count * bits].reshape(-1, bits)
    weight = 1 << np.arange(bits)
    return (b @ (weight[::-1] if high_first else weight)).tolist()


# ---- G.722
WL = (-60, -30, 58, 172, 334, 538, 1198, 3042); RL = (0, 7, 6, 5, 4, 3, 2, 1, 7, 6, 5, 4, 3, 2, 1, 0); WH = (0, -214, 798); RH = (2, 1, 2, 1)
ILB = (2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774, 2834, 2896, 2960, 3025, 3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838, 3922, 4008)
Q2 = (-7408, -1616, 7408, 1616); Q4 = (0, -20456, -12896, -8968, -6288, -4240, -2584, -1200, 20456, 12896, 8968, 6288, 4240, 2584, 1200, 0)
Q6 = (-136, -136, -136, -136, -24808, -21904, -19008, -16704, -14984, -13512, -12280, -11192, -10232, -9360, -8576, -7856, -7192, -6576, -6000, -5456, -4944, -4464, -4008, -3576, -3168, -2776,
      -2400, -2032, -1688, -1360, -1040, -728, 24808, 21904, 19008, 16704, 14984, 13512, 12280, 11192, 10232, 9360, 8576, 7856, 7192, 6576, 6000, 5456, 4944, 4464, 4008, 3576, 3168, 2776, 2400,
      2032, 1688, 1360, 1040, 728, 432, 136, -432, -136)
QMF = (3, -11, 12, 32, -210, 951, 3876, -805, 362, -156, 53, -11)


class Band:
    def __init__(self, step): self.s = self.zeros = self.log = 0; self.step = step; self.r, self.a, self.p, self.d, self.b = [0] * 2, [0] * 2, [0] * 2, [0] * 6, [0] * 6

    def add(self, d):
        r, p = limited(self.s + d), limited(self.zeros + d)
        same = [p >> 15 == q >> 15 for q in self.p]
        lean = limited(self.a[0] * 4)
        lean = min(32767, -lean if same[0] else lean)
        a2 = max(-12288, min(12288, (128 if same[1] else -128) + (lean >> 7) + (self.a[1] * 32512 >> 15)))
        a1 = max(a2 - 15360, min(15360 - a2, (192 if same[0] else -192) + (self.a[0] * 32640 >> 15)))
        self.b = [limited((0 if d == 0 else (128 if q >> 15 == d >> 15 else -128)) + (b * 32640 >> 15)) for b, q in zip(self.b, self.d)]
        self.d, self.r, self.p, self.a = [d] + self.d[:5], [r, self.r[0]], [p, self.p[0]], [a1, a2]
        self.zeros = limited(sum(b * limited(2 * q) >> 15 for b, q in zip(self.b, self.d)))
        self.s = limited(limited((a1 * limited(2 * self.r[0]) >> 15) + (a2 * limited(2 * self.r[1]) >> 15)) + self.zeros)

    def scale(self, add, most, shift):
        self.log = max(0, min(most, (self.log * 127 >> 7) + add))
        e, v = shift - (self.log >> 11), ILB[self.log >> 6 & 31]
        self.step = (v << -e if e < 0 else v >> e) << 2


def g722(data):
    low, high, x, out = Band(32), Band(8), [0] * 24, []
    for c in data:
        lo = c & 63
        rl = max(-16384, min(16383, low.s + (low.step * Q6[lo] >> 15)))
        d = low.step * Q4[lo >> 2] >> 15
        low.scale(WL[RL[lo >> 2]], 18432, 8); low.add(d)
        d = high.step * Q2[c >> 6] >> 15
        rh = max(-16384, min(16383, d + high.s))
        high.scale(WH[RH[c >> 6]], 22528, 10); high.add(d)
        x = x[2:] + [rl + rh, rl - rh]
        out += [limited(sum(x[2 * i + 1] * QMF[11 - i] for i in range(12)) >> 11), limited(sum(x[2 * i] * QMF[i] for i in range(12)) >> 11)]
    return out


# ---- GSM 06.10
INVERSE = (13107, 13107, 13107, 13107, 19223, 17476, 31454, 29708); LEAST = (-32, -32, -16, -16, -8, -8, -4, -4); OFFSET = (0, 0, 4096, -5120, 188, -3584, -682, -2288)
GAINS = (3277, 11469, 21299, 32767); MANTISSAS = (18431, 20479, 22527, 24575, 26623, 28671, 30719, 32767); FIELDS = [6, 6, 5, 5, 4, 4, 3, 3] + ([7, 2, 2, 6] + [3] * 13) * 4


def rounded(a, b): return (a * b + 16384) >> 15


def gsm_frames(data, microsoft):
    size, frames = 65 if microsoft else 33, []
    for at in range(0, len(data) // size * size, size):
        n, p = int.from_bytes(data[at:at + size], "little" if microsoft else "big"), 0 if microsoft else 4
        for _ in range(2 if microsoft else 1):
            f = []
            for w in FIELDS: f.append(n >> (p if microsoft else 264 - p - w) & (1 << w) - 1); p += w
            frames.append(f)
    return frames


def gsm(frames):
    before, v, old, lag, last, out = [0] * 120, [0] * 9, [0] * 8, 40, 0, []
    for f in frames:
        d = list(before)
        for j in range(4):
            new_lag, gain, grid, largest, *x = f[8 + 17 * j:25 + 17 * j]
            e = (largest >> 3) - 1 if largest > 15 else 0
            m = largest - (e << 3)
            if m == 0: e, m = -4, 15
            while m <= 7: m, e = m << 1 | 1, e - 1
            shift = 6 - e
            half = 1 << shift - 1 if shift >= 1 else 0
            pulses = [0] * 40
            for i in range(13): pulses[grid + 3 * i] = limited(rounded(MANTISSAS[m - 8], (2 * x[i] - 7) << 12) + half) >> shift
            if 40 <= new_lag <= 120: lag = new_lag
            for k in range(40): d.append(limited(pulses[k] + rounded(GAINS[gain], d[-lag])))
        ratios = [limited(2 * rounded(INVERSE[i], limited(((f[i] + LEAST[i]) << 10) - OFFSET[i]))) for i in range(8)]
        for first, end, mix in ((0, 13, lambda p, c: limited(limited((p >> 2) + (c >> 2)) + (p >> 1))), (13, 27, lambda p, c: limited((p >> 1) + (c >> 1))),
                                (27, 40, lambda p, c: limited(limited((p >> 2) + (c >> 2)) + (c >> 1))), (40, 160, lambda p, c: c)):
            r = []
            for p, c in zip(old, ratios):
                mixed = mix(p, c)
                size = min(32767, abs(mixed))
                size = size << 1 if size < 11059 else (size + 11059 if size < 20070 else limited((size >> 2) + 26112))
                r.append(-size if mixed < 0 else size)
            for k in range(first, end):
                s = d[120 + k]
                for i in range(7, -1, -1):
                    s = limited(s - rounded(r[i], v[i]))
                    v[i + 1] = limited(v[i] + rounded(r[i], s))
                v[0] = s
                last = limited(s + rounded(last, 28180))
                out.append(limited(2 * last) & ~7)
        old, before = ratios, d[-120:]
    return out


# ---- Yamaha's ADPCM
def yamaha(data, channels):
    codes = [c for b in data for c in (b & 15, b >> 4)]
    codes = codes[:len(codes) // channels * channels]
    p, step, out = [0] * channels, [127] * channels, []
    for i, c in enumerate(codes):
        k = i % channels
        d = (2 * (c & 7) + 1) * step[k] // 8
        p[k] = limited(p[k] - d if c & 8 else p[k] + d)
        step[k] = max(127, min(24576, step[k] * (230, 230, 230, 230, 307, 409, 512, 614)[c & 7] >> 8))
        out.append(p[k])
    return out


# ---- the ADPCM of cards and games. A code moves (sample, step's number or step) on.
IMA = (7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66, 73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
       494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272, 2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
       10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767)
CHANGE = (-1, -1, -1, -1, 2, 4, 6, 8)


def signed(c, d): return -d if c & 8 else d


def ima_step(state, c):
    p, i = state; s = IMA[i]
    d = (s >> 3) + (s if c & 4 else 0) + (s >> 1 if c & 2 else 0) + (s >> 2 if c & 1 else 0)
    return limited(p + signed(c, d)), max(0, min(88, i + CHANGE[c & 7]))


def dialogic_step(state, c):
    p, i = state
    return max(-2048, min(2047, p + signed(c, (2 * (c & 7) + 1) * IMA[8 + i] >> 3))), max(0, min(48, i + CHANGE[c & 7]))


def creative_step(state, c):
    p, step = state
    return limited((p * 254 >> 8) + signed(c, (2 * (c & 7) + 1) * step >> 3)), max(511, min(32767, step * (230, 230, 230, 230, 307, 409, 512, 614)[c & 7] >> 8))


CARDS = {"Dialogic": (dialogic_step, (0, 0), 16), "Creative": (creative_step, (0, 511), 1)}


def card(kind, data, channels):
    step, rest, times = CARDS[kind]
    codes = [c for b in data for c in (b >> 4, b & 15)]
    state, out = [rest] * channels, []
    for i, c in enumerate(codes[:len(codes) // channels * channels]):
        state[i % channels] = step(state[i % channels], c); out.append(state[i % channels][0] * times)
    return out


def nearest(step, state, want):
    """The code whose sample is the nearest, and the state behind it."""
    return min(((c, step(state, c)) for c in range(16)), key=lambda t: abs(t[1][0] - want))


def card_codes(kind, x, channels):
    """x: interleaved samples of 16 bits, as many as fill the bytes."""
    step, rest, times = CARDS[kind]; state, codes = [rest] * channels, []
    for i, v in enumerate(x):
        c, state[i % channels] = nearest(step, state[i % channels], int(v) / times); codes.append(c)
    return bytes(a << 4 | b for a, b in zip(codes[::2], codes[1::2]))


def low_first(codes): return bytes(a | b << 4 for a, b in zip(codes[::2], codes[1::2]))


def game_blocks(kind, x, channels, size):
    """x: samples by channels. The blocks of a file, the last one as short as the sound; and what they play."""
    data, out, at, index = b"", [], 0, [20] * channels
    while at < len(x):
        if kind == "Xbox":
            n = (size // channels - 4) * 2; part = x[at:at + n]; n = len(part) // 8 * 8
            if n == 0: break
            state = [(int(part[0][c]), index[c]) for c in range(channels)]; codes = [[] for _ in range(channels)]; play = np.zeros((n, channels), int)
            data += b"".join(struct.pack("<hBB", *s, 0) for s in state); play[0] = [s[0] for s in state]
            for k in range(1, n + 1):   # the last code does not play
                for c in range(channels):
                    code, state[c] = nearest(ima_step, state[c], int(part[min(k, n - 1)][c])); codes[c].append(code)
                    if k < n: play[k][c] = state[c][0]
            data += b"".join(low_first(codes[c][k:k + 8]) for k in range(0, n, 8) for c in range(channels))
            index = [s[1] for s in state]
        elif kind == "Dk4":
            n = 1 + (size - 4 * channels) * 2 // channels; part = x[at:at + n]; n = 1 + (len(part) - 1) // 2 * 2
            state = [(int(part[0][c]), index[c]) for c in range(channels)]; codes = []; play = [[s[0] for s in state]]
            data += b"".join(struct.pack("<hBB", *s, 0) for s in state)
            for k in range(1, n):
                for c in range(channels): code, state[c] = nearest(ima_step, state[c], int(part[k][c])); codes.append(code)
                play.append([s[0] for s in state])
            data += bytes(a << 4 | b for a, b in zip(codes[::2], codes[1::2]))
            index = [s[1] for s in state]
        else:
            n = (size - 16) * 2 // 3 * 2; part = x[at:at + n]; n = len(part) // 4 * 4   # four samples are six codes, three bytes
            if n == 0: break
            mean, half = [(int(a) + int(b)) >> 1 for a, b in part], [(int(a) - int(b)) >> 1 for a, b in part]
            s, d, codes, play = (mean[0], index[0]), (half[0], index[1]), [], []
            data += struct.pack("<HHIHhhBB", 0, 22050, 0, 0, s[0], d[0], s[1], d[1])
            for k in range(0, n, 2):
                a, s = nearest(ima_step, s, mean[k]); b, d = nearest(ima_step, d, (half[k] + half[k + 1]) / 2); play.append([limited(s[0] + d[0]), limited(s[0] - d[0])])
                e, s = nearest(ima_step, s, mean[k + 1]); play.append([limited(s[0] + d[0]), limited(s[0] - d[0])]); codes += [a, b, e]
            codes += [0] * ((size - 16) * 2 - len(codes) if n == (size - 16) * 2 // 3 * 2 else 0)
            data += low_first(codes)
            index = [s[1], d[1]]
        out += [np.asarray(play)]; at = len(x) if n < len(part) else at + n   # a cut off block is the last one
    return data, np.concatenate(out).reshape(-1)


def decode(kind, bits, channels, data):
    if kind == "G722": out = g722(data)
    elif kind in ("G726", "G726LowFirst"): out = [limited(s) for s in g726(codes_of(data, bits, kind == "G726"), bits)]
    elif kind == "Yamaha": out = yamaha(data, channels)
    elif kind in CARDS: out = card(kind, data, channels)
    else: out = gsm(gsm_frames(data, kind == "GsmMicrosoft"))
    return np.array(out, "<i2")


# ---- files
def ffmpeg(args, data=b""): return subprocess.run(["ffmpeg", "-v", "error", "-y", *args], input=data, capture_output=True, check=True).stdout


def sound(rate, seconds, channels):
    """Tones that glide, with hits and pauses, and noise between."""
    n = int(rate * seconds); t = np.arange(n) / rate; r = np.random.default_rng(5); x = []
    for c in range(channels):
        loud = np.exp(-6 * ((t * (2.3 + c)) % 1)) * (((t * 0.9) % 1) < 0.8)
        x.append(9000 * loud * np.sin(2 * np.pi * (300 + 150 * c + 220 * t) * t) + 5000 * loud * np.sin(2 * np.pi * (rate * 0.31) * t) + r.normal(0, 40, n))
    return np.round(np.stack(x, 1)).clip(-32768, 32767).astype("<i2").tobytes()


def body(file):
    at = file.index(b"data"); return file[at + 8:at + 8 + struct.unpack("<I", file[at + 4:at + 8])[0]]


def said(file):
    """The samples of a channel by the fact chunk: what lies behind them only fills the last block (ffmpeg plays it, too)."""
    at = file.index(b"fact"); return struct.unpack("<I", file[at + 8:at + 12])[0]


def wav(tag, channels, rate, a_second, align, bits, data, more=b"", fact=None):
    f = struct.pack("<HHIIHHH", tag, channels, rate, a_second, align, bits, len(more)) + more
    rest = (b"fact" + struct.pack("<II", 4, fact) if fact is not None else b"") + b"data" + struct.pack("<I", len(data)) + data + bytes(len(data) & 1)
    return b"RIFF" + struct.pack("<I", 12 + len(f) + len(rest)) + b"WAVEfmt " + struct.pack("<I", len(f)) + f + rest


def au(encoding, rate, data): return b".snd" + struct.pack(">IIIII", 28, len(data), encoding, rate, 1) + bytes(4) + data


def aifc(kind, rate, data, samples):
    exponent = rate.bit_length() - 1
    common = struct.pack(">hIh", 1, samples, 16) + struct.pack(">HQ", 16383 + exponent, rate << 63 - exponent) + kind + b"\0\0"
    chunks = b"FVER" + struct.pack(">II", 4, 0xA2805140) + b"COMM" + struct.pack(">I", len(common)) + common + b"SSND" + struct.pack(">III", len(data) + 8, 0, 0) + data + bytes(len(data) & 1)
    return b"FORM" + struct.pack(">I", 4 + len(chunks)) + b"AIFC" + chunks


def caf(kind, rate, channels, packet_bytes, packet_samples, data, play=None):
    table = b"pakt" + struct.pack(">qqqii", 24, len(data) // packet_bytes, play, 0, 0) if play else b""
    return (b"caff" + struct.pack(">HHI", 1, 0, 0x64657363) + struct.pack(">qd", 32, rate) + kind + struct.pack(">IIIII", 0, packet_bytes, packet_samples, channels, 0) + table
            + b"data" + struct.pack(">qI", len(data) + 4, 0) + data)


def sha(samples): return hashlib.sha256(np.asarray(samples, "<i2").tobytes()).hexdigest()[:32]


def random_bytes(count, seed):
    out = bytearray(count); x = seed
    for i in range(count):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out[i] = x >> 16 & 255
    return bytes(out)


def write():
    os.makedirs(OUT, exist_ok=True)
    lines, d = [], tempfile.mkdtemp()

    def encode(rate, seconds, channels, *args, name="x.wav"):
        ffmpeg(["-f", "s16le", "-ar", str(rate), "-ac", str(channels), "-i", "-", "-c:a", *args, "-bitexact", os.path.join(d, name)], sound(rate, seconds, channels))
        return open(os.path.join(d, name), "rb").read()

    def add(name, rate, channels, file, want, heard=True, near=0, what="file"):
        """heard: whether ffmpeg plays such a file; near: how far off it may be."""
        note = "not played by ffmpeg"
        if heard:
            p = os.path.join(d, name); open(p, "wb").write(file)
            got = np.frombuffer(ffmpeg(["-i", p, "-f", "s16le", "-"]), "<i2").astype(int)
            n = min(len(got), len(want)); off = abs(got[:n] - want[:n].astype(int)); note = f"ffmpeg {len(got) // channels} samples, at most {off.max()} off"
            assert 0 <= len(got) - len(want) <= 1024 * channels and off.max() <= near, (name, note, len(want) // channels)
        print(f"{name}: {len(file)} bytes, {len(want) // channels} samples; {note}")
        lines.append("\t".join([what, name, str(rate), str(channels), str(len(want) // channels), sha(want), base64.b64encode(file).decode()]))

    for bits, seconds in ((2, 0.4), (3, 3.3), (4, 0.4), (5, 0.4)):
        file = encode(8000, seconds, 1, "g726", "-b:a", f"{8 * bits}k"); data = body(file)
        add(f"wav_g726_{8 * bits}.wav", 8000, 1, file, decode("G726", bits, 1, data), near=4000)
        if bits == 2: continue
        low = np.packbits(np.unpackbits(np.frombuffer(data, np.uint8)).reshape(-1, bits)[:, ::-1] if len(data) * 8 % bits == 0 else
                          np.unpackbits(np.frombuffer(data[:len(data) // bits * bits], np.uint8)).reshape(-1, bits)[:, ::-1], bitorder="little").tobytes()[:300 * bits]
        want = decode("G726LowFirst", bits, 1, low)
        assert (want == decode("G726", bits, 1, data)[:len(want)]).all()
        add(f"au_g726_{8 * bits}.au", 8000, 1, au({3: 25, 4: 23, 5: 26}[bits], 8000, low), want, near=4000)
        add(f"aifc_g726_{8 * bits}.aifc", 8000, 1, aifc(b"G726", 8000, low, len(want)), want, heard=False)
    data = body(encode(8000, 0.2, 1, "g726", "-b:a", "32k")); want = decode("G726", 4, 1, data)
    for tag in (0x14, 0x40, 0x44, 0x64): add(f"wav_tag_{tag:04x}.wav", 8000, 1, wav(tag, 1, 8000, 4000, 1, 0 if tag == 0x40 else 4, data), want, heard=False)

    file = encode(16000, 1.7, 1, "g722"); data = body(file); want = decode("G722", 4, 1, data)
    add("wav_g722.wav", 16000, 1, file, want)
    data, want = data[:1500], want[:3000]
    add("wav_tag_0065.wav", 16000, 1, wav(0x65, 1, 16000, 8000, 1, 4, data), want, heard=False)
    add("au_g722.au", 16000, 1, au(24, 16000, data), want)
    add("aifc_g722.aifc", 16000, 1, aifc(b"G722", 16000, data, 3000), want)

    file = encode(8000, 3.3, 1, "libgsm_ms"); data = body(file); want = decode("GsmMicrosoft", 4, 1, data)
    add("wav_gsm.wav", 8000, 1, file, want[:said(file)])
    add("wav_gsm_fact.wav", 8000, 1, wav(0x31, 1, 8000, 1625, 65, 0, data[:650], struct.pack("<H", 320), 3100), want[:3100])
    add("caf_gsm_ms.caf", 8000, 1, caf(b"ms\0\x31", 8000., 1, 65, 320, data[:650], 3000), want[:3000])
    file = encode(8000, 0.4, 1, "libgsm", "-f", "gsm", name="x.gsm"); want = decode("Gsm", 4, 1, file)
    add("gsm.gsm", 8000, 1, file, want)
    add("aifc_gsm.aifc", 8000, 1, aifc(b"GSM ", 8000, file, len(want)), want)
    add("caf_gsm.caf", 8000, 1, caf(b"agsm", 8000., 1, 33, 160, file), want)

    for channels in (1, 2, 3):
        if channels < 3: file = encode(22050, 1.3 if channels == 1 else 0.3, channels, "adpcm_yamaha")
        else: file = wav(0x20, 3, 22050, 33075, 1536, 4, random_bytes(3000, 77))
        want = decode("Yamaha", 4, channels, body(file))
        add(f"wav_yamaha_{channels}.wav", 22050, channels, file, want if channels == 3 else want[:said(file) * channels], heard=channels < 3)

    for kind, tag, rate in (("Dialogic", 0x17, 8000), ("Creative", 0x200, 22050)):
        for channels in (1, 2):
            data = card_codes(kind, np.frombuffer(sound(rate, 9600 / rate / channels, channels), "<i2"), channels)
            add(f"wav_{kind.lower()}_{channels}.wav", rate, channels, wav(tag, channels, rate, rate * channels // 2, channels, 4, data, fact=9600 // channels), decode(kind, 4, channels, data))
    data = card_codes("Dialogic", np.frombuffer(sound(8000, 0.1, 1), "<i2"), 1)
    add("wav_tag_0010.wav", 8000, 1, wav(0x10, 1, 8000, 4000, 256, 4, data), decode("Dialogic", 4, 1, data))
    # ffmpeg rounds in another way: less than 1 % of the loudest off. The end of each file is a cut off block
    for name, kind, tag, channels, size, seconds in (("xbox_1", "Xbox", 0x69, 1, 36, 0.1), ("xbox_2", "Xbox", 0x69, 2, 72, 0.1), ("dk4_1", "Dk4", 0x61, 1, 512, 0.21), ("dk4_2", "Dk4", 0x61, 2, 1024, 0.17),
                                                     ("dk3", "Dk3", 0x62, 2, 1024, 0.2), ("xbox_6", "Xbox", 0x69, 6, 216, 0.02)):
        data, want = game_blocks(kind, np.frombuffer(sound(22050, seconds, channels), "<i2").reshape(-1, channels), channels, size)
        file = wav(tag, channels, 22050, 11025 * channels, size, 4 if kind == "Xbox" else 16, data, struct.pack("<H", 64) if kind == "Xbox" else b"")
        add(f"wav_{name}.wav", 22050, channels, file, want, heard=channels <= 2, near=100, what="blocks")

    # CAF with the ADPCM of WAV: the blocks of a WAV file, whose sound ffmpeg plays
    for name, codec, tag, samples in (("ima", "adpcm_ima_wav", 0x11, 505), ("ms", "adpcm_ms", 2, 500)):
        file = encode(8000, 0.4, 1, codec, "-block_size", "256"); data = body(file); data = data[:len(data) // 256 * 256]
        want = np.frombuffer(ffmpeg(["-i", os.path.join(d, "x.wav"), "-f", "s16le", "-"]), "<i2")[:len(data) // 256 * samples]
        add(f"caf_{name}.caf", 8000, 1, caf(b"ms\0" + bytes([tag]), 8000., 1, 256, samples, data), want, heard=False)

    # Matroska with a WAVEFORMATEX
    for name, args, kind in (("g722", ("g722",), "G722"), ("gsm", ("libgsm_ms",), "GsmMicrosoft"), ("g726", ("g726", "-b:a", "32k"), "G726")):
        rate = 16000 if name == "g722" else 8000
        data = body(encode(rate, 0.3, 1, *args)); file = encode(rate, 0.3, 1, *args, name="x.mka")
        # the encoder's delay, in ns: element CodecDelay, whose size has one byte here
        at = file.find(b"\x56\xAA"); delay = 0 if at < 0 else round(int.from_bytes(file[at + 3:at + 3 + (file[at + 2] & 127)], "big") * rate / 1e9)
        assert delay < 100
        add(f"{name}.mka", rate, 1, file, decode(kind, 4, 1, data)[delay:], near=4000 if name == "g726" else 0)

    for kind, bits, channels, count in (("G726", 2, 1, 6400), ("G726", 3, 1, 9601), ("G726", 4, 1, 12800), ("G726", 5, 1, 16002), ("G726LowFirst", 3, 1, 1000), ("G722", 4, 1, 12800),
                                        ("Gsm", 4, 1, 33 * 160 + 20), ("GsmMicrosoft", 4, 1, 65 * 81), ("Yamaha", 4, 1, 12800), ("Yamaha", 4, 2, 9001), ("Yamaha", 4, 5, 4001),
                                        ("Dialogic", 4, 1, 12800), ("Dialogic", 4, 2, 9001), ("Dialogic", 4, 3, 4001), ("Creative", 4, 1, 12800), ("Creative", 4, 2, 9001)):
        want = decode(kind, bits, channels, random_bytes(count, count + bits))
        lines.append("\t".join(["codes", kind, str(bits), str(channels), str(count), str(count + bits), str(len(want) // channels), sha(want)]))
    open(os.path.join(OUT, "telephone.tsv"), "w", newline="\n").write("\n".join(lines) + "\n")
    print(len(lines), "lines,", os.path.getsize(os.path.join(OUT, "telephone.tsv")), "bytes")


# ---- the ITU's sequences: their output is A-law or mu-law, chosen so that coding it again gives the same codes (the synchronous coding adjustment)
QUANTIZER = {2: [261], 3: [8, 218, 331], 4: [-124, 80, 178, 246, 300, 349, 400], 5: [-122, -16, 68, 139, 198, 250, 298, 339, 378, 413, 445, 475, 502, 528, 553]}


def to_a(p):
    p >>= 3; mask = 0xD5
    if p < 0: mask, p = 0x55, -p - 1
    s = next((i for i in range(8) if p <= (0x20 << i) - 1), 8)
    return 0x7F ^ mask if s > 7 else (s << 4 | (p >> 1 if s < 2 else p >> s) & 15) ^ mask


def from_a(a):
    a ^= 0x55; t, s = (a & 15) << 4, a >> 4 & 7
    t = t + 8 if s == 0 else t + 0x108 << s - 1
    return t if a & 0x80 else -t


def to_mu(p):
    p >>= 2; mask = 0xFF
    if p < 0: mask, p = 0x7F, -p
    p = min(p, 8159) + 33
    s = next((i for i in range(8) if p <= (0x40 << i) - 1), 8)
    return 0x7F ^ mask if s > 7 else (s << 4 | p >> s + 1 & 15) ^ mask


def from_mu(u):
    u = ~u & 255; t = ((u & 15) << 3) + 0x84 << (u >> 4 & 7)
    return 0x84 - t if u & 0x80 else t - 0x84


def adjusted(trace, bits, a_law):
    out, half, limits = [], 1 << bits - 1, QUANTIZER[bits]
    for s, foretold, step, c in trace:
        v = to_a((-1 if s <= -32768 else s) >> 1 << 3) if a_law else to_mu((0 if s <= -32768 else s) << 2)
        d = ((from_a(v) if a_law else from_mu(v)) >> 2) - foretold
        e = (abs(d) >> 1).bit_length()
        log = (e << 7) + ((abs(d) << 7) >> e & 127) - (step >> 2)
        q = sum(log >= x for x in limits)
        q = 2 * half - 1 - q if d < 0 else (2 * half - 1 if q == 0 and bits != 2 else q)
        if q != c:
            down = (q ^ half) > (c ^ half)
            if a_law:
                x = v ^ 0x55
                if v & 0x80: v = (0x55 if v == 0xD5 else x - 1 ^ 0x55) if down else (0xAA if v == 0xAA else x + 1 ^ 0x55)
                else: v = (0x2A if v == 0x2A else x + 1 ^ 0x55) if down else (0xD5 if v == 0x55 else x - 1 ^ 0x55)
            elif down: v = (0x7E if v == 0xFF else v + 1) if v & 0x80 else max(v - 1, 0)
            else: v = max(v - 1, 0x80) if v & 0x80 else (0xFE if v == 0x7F else v + 1)
        out.append(v)
    return out


def check(folder):
    same = cases = 0
    for bits in (2, 3, 4, 5):
        k = 8 * bits
        for i, o in ([(f"{h}{k}f{a}.i", f"{h}{k}f{b}.o") for h in ("rn", "rv") for a, b in ("aa", "mm", "ax", "mc")] + [(f"i{k}", f"ri{k}f{a}.o") for a in "am"]):
            trace = []; g726(np.fromfile(os.path.join(folder, i), "<u2").tolist(), bits, trace)
            cases += 1; ok = adjusted(trace, bits, o[-3] in "ac") == np.fromfile(os.path.join(folder, o), "<u2").tolist(); same += ok
            if not ok: print("differs:", o)
    print(same, "of", cases, "of the ITU's sequences"); assert same == cases == 40


if __name__ == "__main__":
    if sys.argv[1:2] == ["check"]: check(sys.argv[2])
    elif sys.argv[1:] == ["write"]: write()
    else: print(__doc__)

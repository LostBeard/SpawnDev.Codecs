"""Ogg Vorbis files with floors of type 0 (a spectral envelope as line spectral pairs), and what libvorbis plays.

Xiph's encoders wrote floor 0 until 2001; every decoder still has to play it. No encoder of today writes it, so these files are
made here: the headers are written field by field, and the audio packets are random bits, but for the packet header and the
amplitudes of the floors (random ones would soon be louder than a float can say). Every codebook is complete, so any bits are a
valid packet, and a packet that ends early ends at any place there is.

    python make_vorbis_floor0_fixtures.py write <folder with libvorbis-1.3.7 and libogg-1.3.5> <fixture folder>
    python make_vorbis_floor0_fixtures.py check <folder with libvorbis-1.3.7 and libogg-1.3.5>     (also against ffmpeg)

The reference is libvorbis 1.3.7 (BSD), compiled with vorbisref/vdec.c. One stream has an amplitude of 40 bits, which the format
allows and libvorbis cannot read; its reference is ffmpeg.
Three channels are left, centre, right in Vorbis; the samples written here have the order of WAV files: left, right, centre.
"""
import gzip, math, os, random, struct, subprocess, sys, tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


class Bits:
    def __init__(self):
        self.v, self.n = 0, 0

    def w(self, value, bits):
        assert 0 <= value < (1 << bits) or bits == 0, (value, bits)
        self.v |= value << self.n
        self.n += bits

    def bytes(self):
        return self.v.to_bytes((self.n + 7) // 8, "little")


def ilog(x):
    return x.bit_length()


def float32(x):
    """Vorbis's own float: 21 bits of mantissa, exponent with bias 788, sign."""
    if x == 0:
        return 0
    m, e = math.frexp(abs(x))
    m, e = round(m * (1 << 21)), e - 21          # as libvorbis writes it: the highest bit of the mantissa set
    return (0x80000000 if x < 0 else 0) | (e + 788) << 21 | m


def book(w, dims, entries, lookup=0, low=0.0, step=1.0, bits=4, sequence=0, values=()):
    """A codebook whose codewords all have the same length (entries = a power of two), so that any bits are codewords."""
    length = ilog(entries - 1)
    assert 1 << length == entries and length > 0
    w.w(0x564342, 24); w.w(dims, 16); w.w(entries, 24)
    w.w(0, 1); w.w(0, 1)                              # not ordered, not sparse
    for _ in range(entries):
        w.w(length - 1, 5)
    w.w(lookup, 4)
    if lookup:
        w.w(float32(low), 32); w.w(float32(step), 32); w.w(bits - 1, 4); w.w(sequence, 1)
        for v in values:
            w.w(v, bits)


def lsp_book(rnd, w, dims, per_dim, step, kind):
    """Vectors of rising frequencies, `step` apart on average. kind 1: products of `per_dim` values, 2: a list of vectors.
    Returns the vectors."""
    if kind == 1:                                     # every value counts from the one before (sequence flag)
        steps = [step * 0.7 + step * 0.6 / 15 * round(i * 15 / (per_dim - 1)) for i in range(per_dim)]
        vectors = []
        for e in range(per_dim ** dims):
            at, v = 0.0, []
            for d in range(dims):
                at += steps[e // per_dim ** d % per_dim]
                v.append(at)
            vectors.append(v)
        book(w, dims, per_dim ** dims, 1, step * 0.7, step * 0.6 / 15, 4, 1, [round(i * 15 / (per_dim - 1)) for i in range(per_dim)])
    else:                                             # values counted from the vector's start
        entries, values = per_dim, []
        for _ in range(entries):
            at = 0.0
            for _ in range(dims):
                at += rnd.uniform(0.7, 1.3)
                values.append(round(at / (1.3 * dims) * 1023))
        book(w, dims, entries, 2, 0.0, step * 1.3 * dims / 1023, 10, 0, values)
        vectors = [[v * step * 1.3 * dims / 1023 for v in values[e * dims:(e + 1) * dims]] for e in range(entries)]
    return vectors


def bark(x):
    return 13.1 * math.atan(.00074 * x) + 2.24 * math.atan(x * x * 1.85e-8) + 1e-4 * x


def places(floor, b0, b1):
    """2 * cos of the frequencies at which this floor's envelope is computed, for both block sizes."""
    _, rate, ln = floor[:3]
    ks = {min(ln - 1, int(bark(rate / 2 / n * j) * ln / bark(rate / 2))) for n in (1 << b0 >> 1, 1 << b1 >> 1) for j in range(n)}
    return 2 * np.cos(np.pi / ln * np.array(sorted(ks)))


def top(lsp, w):
    """The largest value of 1 / |A| over the frequencies, A being the filter with these line spectral frequencies."""
    c = 2 * np.cos(np.array(lsp))
    q = 0.25 * np.prod((w[:, None] - c[None, 0::2]) ** 2, axis=1)
    p = 0.25 * np.prod((w[:, None] - c[None, 1::2]) ** 2, axis=1)
    p, q = (p * (4 - w * w), q) if len(lsp) & 1 else (p * (2 - w), q * (2 + w))
    return float(np.max(1 / np.sqrt(np.maximum(p + q, 1e-30))))


# name, seed, channels, rate, block sizes (log2), floors, residue type, packets
# floor 0: (order, rate, bark map, amplitude bits, amplitude dB, [(dims, values per dimension or entries, kind)])
STREAMS = [
    ("order12_30", 1, 2, 44100, 6, 8, [(12, 44100, 64, 10, 130, [(1, 16, 1), (3, 4, 1)]), (30, 44100, 256, 12, 150, [(2, 8, 1), (3, 4, 1)])], 0, 30),
    ("order9", 2, 1, 44100, 6, 7, [(9, 44100, 64, 10, 130, [(1, 16, 1), (3, 4, 1)])], 1, 40),
    ("order1_2", 3, 2, 22050, 6, 7, [(1, 22050, 32, 4, 90, [(1, 8, 1)]), (2, 22050, 32, 6, 90, [(2, 16, 2)])], 1, 40),
    ("order31_vectors", 4, 1, 32000, 7, 8, [(31, 32000, 128, 8, 120, [(4, 64, 2), (5, 32, 2), (8, 64, 2)])], 1, 24),
    ("order64", 5, 1, 48000, 6, 9, [(64, 48000, 512, 9, 140, [(7, 32, 2)])], 1, 14),
    ("order255", 6, 1, 48000, 8, 9, [(255, 48000, 1024, 7, 100, [(16, 32, 2)])], 0, 12),
    ("sixteen_books", 7, 1, 16000, 6, 7, [(10, 16000, 48, 5, 80, [(1 + i % 5, 16, 2) for i in range(16)])], 1, 40),
    ("map_of_one", 8, 1, 8000, 6, 6, [(8, 8000, 1, 6, 60, [(2, 4, 1)])], 1, 30),
    ("map_of_65535", 9, 1, 44100, 6, 8, [(16, 65535, 65535, 31, 255, [(2, 4, 1)])], 1, 20),
    ("rate_of_one", 10, 1, 44100, 6, 7, [(6, 1, 100, 1, 40, [(3, 4, 1)])], 1, 30),
    ("floors_0_and_1", 11, 3, 44100, 6, 8, [(14, 44100, 64, 8, 110, [(2, 4, 1)]), "floor1"], 2, 30),
    ("forty_bits", 12, 1, 44100, 6, 7, [(12, 44100, 64, 40, 130, [(3, 4, 1)])], 1, 20),
]


def headers(s):
    name, seed, channels, rate, b0, b1, floors, residue_type, packets = s
    rnd = random.Random(seed)
    ident = b"\x01vorbis" + struct.pack("<IBIiiiBB", 0, channels, rate, 0, 0, 0, b1 << 4 | b0, 1)
    comment = b"\x03vorbis" + struct.pack("<I", 8) + b"SpawnDev" + struct.pack("<I", 0) + b"\x01"
    w = Bits()
    for c in b"\x05vorbis":
        w.w(c, 8)
    # books 0 to 2: classes, coarse and fine residues; 3: floor 1's; then the floors' own
    lsp = [(f, b) for f in floors if f != "floor1" for b in f[5]]
    w.w(4 + len(lsp) - 1, 8)
    book(w, 2, 16)
    book(w, 2, 16, 1, -0.015, 0.01, 2, 0, [0, 1, 2, 3])
    book(w, 4, 16, 1, -0.002, 0.004, 1, 0, [0, 1])
    book(w, 1, 32)
    vectors = {}
    for f, (dims, per_dim, kind) in lsp:
        vectors.setdefault(id(f), []).append(lsp_book(rnd, w, dims, per_dim, math.pi / (f[0] + 1), kind))
    w.w(0, 6); w.w(0, 16)
    w.w(len(floors) - 1, 6)
    at = 4
    for f in floors:
        if f == "floor1":
            w.w(1, 16); w.w(2, 5); w.w(0, 4); w.w(0, 4)       # two partitions of class 0
            w.w(2, 3); w.w(0, 2); w.w(3 + 1, 8)               # three posts each, one book
            w.w(1, 2); w.w(7, 4)
            for x in (3, 9, 20, 40, 70, 100):
                w.w(x, 7)
        else:
            order, frate, bark, bits, db, books = f
            w.w(0, 16); w.w(order, 8); w.w(frate, 16); w.w(bark, 16); w.w(bits, 6); w.w(db, 8); w.w(len(books) - 1, 4)
            for i in range(len(books)):
                w.w(at + i, 8)
            at += len(books)
    w.w(1, 6)                                                 # two residues, for short and long blocks
    for b in (b0, b1):
        end = (1 << b) // 2 * (channels if residue_type == 2 else 1)
        w.w(residue_type, 16); w.w(0, 24); w.w(end, 24); w.w(7, 24); w.w(3, 6); w.w(0, 8)
        cascade = (0, 2, 4, 6)
        for c in cascade:
            w.w(c, 3); w.w(0, 1)
        for c in cascade:
            if c & 2:
                w.w(1, 8)
            if c & 4:
                w.w(2, 8)
    # Two mappings: for short and long blocks. With several floors in a stream of three channels: two submaps, one floor each.
    mixed = channels > 2
    w.w(1, 6)
    for size in range(2):
        w.w(0, 16)
        w.w(1, 1) if mixed else w.w(0, 1)
        if mixed:
            w.w(1, 4)
        if channels > 1:
            w.w(1, 1); w.w(0, 8); w.w(0, ilog(channels - 1)); w.w(1, ilog(channels - 1))
        else:
            w.w(0, 1)
        w.w(0, 2)
        if mixed:
            for c in range(channels):
                w.w((c + size) & 1, 4)
        for sub in range(2 if mixed else 1):
            w.w(0, 8); w.w(sub if mixed else size % len(floors), 8); w.w(size, 8)
    w.w(1, 6)
    for size in range(2):
        w.w(size, 1); w.w(0, 16); w.w(0, 16); w.w(size, 8)
    w.w(1, 1)
    return ident, comment, w.bytes(), vectors


def audio(s, vectors, whole):
    name, seed, channels, rate, b0, b1, floors, residue_type, packets = s
    rnd = random.Random(seed + 1000)
    grids = {id(f): places(f, b0, b1) for f in floors if f != "floor1"}
    longs = [0 if b0 == b1 else int(rnd.random() < 0.6) for _ in range(packets + 2)]
    out = []
    for i in range(1, packets + 1):
        w = Bits()
        w.w(0, 1); w.w(longs[i], 1)
        if longs[i]:
            w.w(longs[i - 1], 1); w.w(longs[i + 1], 1)
        for c in range(channels):
            f = floors[(c + longs[i]) & 1 if channels > 2 else longs[i] % len(floors)]
            if f == "floor1":
                w.w(1, 1); w.w(rnd.getrandbits(14), 14); w.w(rnd.getrandbits(30), 30)
                continue
            order, _, _, bits, db, books = f
            if rnd.random() < 0.1:
                w.w(0, bits)                                  # a silent channel: nothing else is written for its floor
                continue
            # vectors until the envelope's top lies between -20 and 10 dB with an amplitude there is
            while True:
                chosen = rnd.randrange(len(books))
                own = vectors[id(f)][chosen]
                entries = [rnd.randrange(len(own)) for _ in range(-(-order // books[chosen][0]))]
                lsp, last = [], 0.0
                for e in entries:
                    lsp += [last + x for x in own[e]]
                    last = lsp[min(order, len(lsp)) - 1]
                high = top(lsp[:order], grids[id(f)])
                loud = round((db + rnd.uniform(-20, 10)) / high / db * ((1 << bits) - 1))
                if 0 < loud < 1 << bits and loud * db / ((1 << bits) - 1) * high - db < 20:
                    break
            w.w(loud, bits)
            if rnd.random() < 0.05 and len(books) == 3:
                w.w(3, 2)                                     # there is no such book: the channel is silent
                continue
            w.w(chosen, ilog(len(books)))
            length = ilog(len(own) - 1)
            for e in entries:
                w.w(int(format(e, "0%db" % length)[::-1], 2), length)
        # In a residue of type 0 the specification keeps what was read before the packet's end; libvorbis drops the last
        # partition. So these packets end inside of the floors or not at all.
        floors_end = w.n // 8
        rest = (1 << b1) * channels if whole or residue_type == 0 else rnd.choice((4, 40, 40 + (1 << (b1 - 2)) * channels))
        w.w(rnd.getrandbits(rest * 8), rest * 8)
        p = w.bytes()
        if rnd.random() < 0.25 and not whole:
            p = p[:rnd.randint(1, max(1, floors_end) if residue_type == 0 else len(p))]
        out.append((p, 1 << (b1 if longs[i] else b0)))
    return out


CRC = []
for i in range(256):
    r = i << 24
    for _ in range(8):
        r = (r << 1 ^ 0x04C11DB7 if r & 0x80000000 else r << 1) & 0xFFFFFFFF
    CRC.append(r)


def page(packets, granule, flags, number):
    lacing = b"".join(b"\xff" * (len(p) // 255) + bytes([len(p) % 255]) for p in packets)
    assert len(lacing) <= 255
    h = b"OggS" + struct.pack("<BBqIIIB", 0, flags, granule, 0x46304630, number, 0, len(lacing)) + lacing + b"".join(packets)
    c = 0
    for b in h:
        c = (c << 8 & 0xFFFFFFFF) ^ CRC[c >> 24 ^ b]
    return h[:22] + struct.pack("<I", c) + h[26:]


def ogg(s, whole):
    ident, comment, setup, vectors = headers(s)
    out = [page([ident], 0, 2, 0), page([comment, setup], 0, 0, 1)]
    done, before, group = 0, 0, []
    all_packets = audio(s, vectors, whole)
    for i, (p, n) in enumerate(all_packets):
        if before:
            done += before // 4 + n // 4
        before = n
        group.append(p)
        last = i == len(all_packets) - 1
        if last or len(group) == 8:
            out.append(page(group, done, 4 if last else 0, len(out)))
            group = []
    return b"".join(out)


def build(refs):
    """vdec.exe from libvorbis's and libogg's own sources, in a folder of its own."""
    folder = os.path.join(tempfile.gettempdir(), "vorbis_floor0_ref")
    os.makedirs(folder, exist_ok=True)
    exe = os.path.join(folder, "vdec.exe")
    if os.path.exists(exe) and os.path.getmtime(exe) > os.path.getmtime(os.path.join(HERE, "vorbisref", "vdec.c")):
        return exe
    v, o = os.path.join(refs, "libvorbis-1.3.7"), os.path.join(refs, "libogg-1.3.5")
    lib = "mdct smallft block envelope window lsp lpc analysis synthesis psy info floor1 floor0 res0 mapping0 registry codebook sharedbook lookup bitrate"
    sources = [os.path.join(HERE, "vorbisref", "vdec.c")] + [os.path.join(o, "src", f + ".c") for f in ("framing", "bitwise")] + [os.path.join(v, "lib", f + ".c") for f in lib.split()]
    bat = os.path.join(folder, "build.bat")
    with open(bat, "w") as f:
        f.write('@echo off\ncall "C:\\Program Files (x86)\\Microsoft Visual Studio\\2022\\BuildTools\\VC\\Auxiliary\\Build\\vcvars64.bat" >nul\ncd /d "%s"\n' % folder)
        f.write("cl /nologo /O2 /fp:precise /W0 /D_CRT_SECURE_NO_WARNINGS /I%s /I%s /I%s %s /Fe:vdec.exe >build.log\n" % (
            os.path.join(v, "lib"), os.path.join(v, "include"), os.path.join(o, "include"), " ".join(sources)))
    env = {k: x for k, x in os.environ.items() if k.lower() != "nodefaultcurrentdirectoryinexepath"}
    subprocess.run(["cmd", "/c", bat], env=env, capture_output=True, check=True)
    return exe


def played(exe, file):
    out = file + ".f32"
    subprocess.run([exe, file, out], check=True, capture_output=True)
    with open(out, "rb") as f:
        return f.read()


def ffmpeg(file):
    r = subprocess.run(["ffmpeg", "-v", "error", "-cpuflags", "0", "-c:a", "vorbis", "-i", file, "-f", "f32le", "-"], capture_output=True)
    if r.returncode:
        assert b"lookup type not supported" in r.stderr or b"Insufficient output" in r.stderr, r.stderr
        return b""
    return r.stdout


def shortened(pcm):
    """The samples with 16 bits of mantissa: enough for a comparison, and a third smaller."""
    out = []
    for (x,) in struct.iter_unpack("<f", pcm):
        m, e = math.frexp(x)
        out.append(struct.pack("<f", math.ldexp(round(m * 65536), e - 16))[1:] if x else b"\0\0\0")
    return b"".join(o[i:i + 1] for i in range(3) for o in out)      # byte planes: they pack better


def floats(pcm):
    return np.frombuffer(pcm, "<f4").astype(np.float64)


def main():
    mode, refs = sys.argv[1], sys.argv[2]
    exe = build(refs)
    folder = sys.argv[3] if mode == "write" else None
    total = 0
    work = tempfile.mkdtemp()
    for s in STREAMS:
        name, file = s[0], os.path.join(work, s[0] + ".ogg")
        libvorbis_can = name != "forty_bits"
        # With whole packets libvorbis and ffmpeg must agree (ffmpeg has its own way with packets that end early, and reads no
        # codebooks of vectors).
        with open(file, "wb") as f:
            f.write(ogg(s, True))
        theirs = floats(ffmpeg(file))
        if libvorbis_can:
            whole = floats(played(exe, file))
            peak = np.abs(whole).max()
            agree = "ffmpeg cannot play it" if len(theirs) == 0 else "ffmpeg differs by %.2g of the peak" % (np.abs(whole - theirs).max() / peak)
            assert len(theirs) in (0, len(whole)) and (len(theirs) == 0 or np.abs(whole - theirs).max() < 1e-4 * peak), agree
        else:
            agree = "ffmpeg is the reference"
        data = ogg(s, not libvorbis_can)
        with open(file, "wb") as f:
            f.write(data)
        ours = played(exe, file) if libvorbis_can else ffmpeg(file)
        a = floats(ours)
        print("%-16s %5d bytes, %5d samples, peak %.3f, silent %4.1f %%; %s" % (name, len(data), len(a), np.abs(a).max(), 100 * np.mean(a == 0), agree))
        assert np.isfinite(a).all() and np.abs(a).max() > 0
        if mode == "write":
            os.makedirs(folder, exist_ok=True)
            if s[2] == 3:
                ours = np.frombuffer(ours, "<f4").reshape(-1, 3)[:, [0, 2, 1]].tobytes()
            packed = gzip.compress(shortened(ours), 9, mtime=0)
            for ending, content in ((".ogg", data), (".f32.gz", packed)):
                with open(os.path.join(folder, name + ending), "wb") as f:
                    f.write(content)
                total += len(content)
    if mode == "write":
        print("%d bytes written" % total)


if __name__ == "__main__":
    main()

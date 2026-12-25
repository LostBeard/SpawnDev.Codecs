# Test films for the grain estimation: integers only, so that the C# test makes the same (CodecsTestBase.Av1DenoiseTests.cs, NoisyFilm). mk.py <out> <w> <h> <format> <depth> <frames> <strength> [clean out]; from picture 3 on the noise is twice as strong
import sys
out, w, h, f, depth, frames, strength = sys.argv[1], *map(int, sys.argv[2:8])
sx, sy = f != 444, f == 420
M = 0xFFFFFFFF
class R:
    def __init__(s, seed): s.s = seed
    def n(s):               # -96..96 or so, near a bell curve: four bytes of an LCG
        t = 0
        for _ in range(4):
            s.s = (s.s * 1664525 + 1013904223) & M
            t += s.s >> 24
        return t - 510      # deviation 148
def plane(r, pw, ph, base, luma, k, strength):
    # white noise, then smoothed across and down a little (a camera's), as strong as the brightness says
    white = [[r.n() for _ in range(pw + 2)] for _ in range(ph + 2)]
    o = []; q = []
    for y in range(ph):
        row = []; own = []
        for x in range(pw):
            g = 4 * white[y+1][x+1] + 2 * white[y+1][x] + white[y][x+1]
            v = base(x, y)
            own.append(v)
            l = v if luma is None else luma(x, y)
            row.append((v * 16 * 256 + g * strength * (64 + l) // 64) >> 12)      # g: deviation 678
        o.append(row); q.append(own)
    return o, q
data = bytearray(); clean = bytearray()
top = (1 << depth) - 1
for k in range(frames):
    r = R(12345 + k)
    Y = lambda x, y: 30 + (x + k) * 170 // w + (40 if ((x // 48) + (y // 48)) % 3 == 1 else 0)
    U = lambda x, y: 110 + y * 40 // h
    V = lambda x, y: 150 - x * 40 // w
    L = lambda x, y: Y(x << sx, y << sy)
    for b, l, pw, ph in ((Y, None, w, h), (U, L, (w + sx) >> sx, (h + sy) >> sy), (V, L, (w + sx) >> sx, (h + sy) >> sy)):
        noisy, bare = plane(r, pw, ph, b, l, k, strength * (2 if k >= 3 else 1))
        for rows, to in ((noisy, data), (bare, clean)):
            for row in rows:
                for v in row:
                    v = min(max(v, 0), 255)
                    to += bytes([v]) if depth == 8 else (v << (depth - 8)).to_bytes(2, "little")
open(out, "wb").write(data)
if len(sys.argv) > 8: open(sys.argv[8], "wb").write(clean)

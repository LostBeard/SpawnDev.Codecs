"""ColorQuantizerGpu's algorithm, step by step in numpy: the reference for its tests and for the fixtures of the encoders that use it.

All arithmetic is in integers of 32 bits, and the few 32-bit floats it compares are exact, so every backend must give these very palettes.

  points     A pixel is (r, g, b, a) with the colours multiplied by alpha; the error of a pixel is half the sum of its squared
             differences over black and over white, which is the plain squared distance for opaque ones. Pixels are gathered in
             bins (64 x 64 x 64 for opaque ones, 32 x 32 x 32 x 32 for the others), each a point: the mean of its pixels in
             sixteenths, and a weight.
  entries    are free, solid (opaque: the only ones opaque pixels may take; the first one stays) or clear (transparent black, never
             moved).
  search     k-means that starts with one entry of each needed kind and doubles them: each entry with an error is split along
             the axis of its largest variance. Then rounds in which up to 32 entries that are worth least are moved to where the
             error is largest, and four rounds over the pixels themselves (an even sample of at most 2^18), two of them with moves.
"""
import math
import numpy as np

try:
    import numba
except ImportError:
    numba = None        # the same numbers, slower

UNUSED, FREE, SOLID, CLEAR = 0, 1, 2, 3
SLOTS = 1 << 18           # bins of opaque pixels; those of the others follow
MAX_WEIGHT = 1 << 18      # of all points together, about
MAX_COUNTED = 1 << 25     # pixels that go into the bins
SAMPLES = 1 << 18
PER_LAUNCH = 1 << 22      # threads
SPLIT_ROUNDS, MOVE_ROUNDS, REST_ROUNDS, PIXEL_MOVE_ROUNDS, PIXEL_ROUNDS, MOVES = 2, 9, 3, 2, 2, 32
NEVER = 0xFFFFFFFF


def points_of(rgba, threshold):
    """Premultiplied (r, g, b, a) of every pixel; threshold >= 0: below it a pixel is left out (-1), the others are opaque."""
    px = rgba.reshape(-1, 4).astype(np.int64)
    a = px[:, 3:4]
    if threshold >= 0:
        out = np.concatenate([px[:, :3], np.full_like(a, 255)], 1)
        out[px[:, 3] < threshold] = -1
        return out
    return np.concatenate([(px[:, :3] * a + 127) // 255, a], 1)


def picked(count, step):
    """The pixels a launch over every step-th pixel looks at."""
    i = np.arange(count // step, dtype=np.uint64)
    if step == 1:
        return i.astype(np.int64)
    dice = (((i % np.uint64(PER_LAUNCH)) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)) >> np.uint64(16)
    return (i * np.uint64(step) + dice % np.uint64(step)).astype(np.int64)


def bins_of(points):
    used = points[points[:, 3] > 0]
    clear = bool((points[:, 3] == 0).any())
    solid = used[:, 3] == 255
    r, g, b, a = used.T
    key = np.where(solid, (r >> 2) << 12 | (g >> 2) << 6 | (b >> 2), SLOTS + ((r >> 3) << 15 | (g >> 3) << 10 | (b >> 3) << 5 | (a >> 3)))
    keys, at, count = np.unique(key, return_inverse=True, return_counts=True)
    total, shift = len(used), 0
    while total >> shift > MAX_WEIGHT:
        shift += 1
    mean = np.zeros((len(keys), 4), np.int64)
    for c in range(4):
        s = np.bincount(at, used[:, c], len(keys)).astype(np.int64)      # exact: far below 2^53
        mean[:, c] = (s * 16 + count // 2) // np.maximum(count, 1)
    # a weight is rounded up as often as its fraction says, by a hash of the bin
    dice = ((keys.astype(np.uint64) * np.uint64(2654435761)) & np.uint64(0xFFFFFFFF)).astype(np.int64) >> (32 - shift) if shift else 0
    weight = (count + dice) >> shift
    return mean[weight > 0], weight[weight > 0], clear, bool(solid.any()), bool((~solid).any()), total


def nearest_two(p, entries, kinds):
    """For every point its entry, the distance to it and to the second one (1 << 30: there is none)."""
    near, least, second = np.zeros(len(p), np.int64), np.zeros(len(p), np.int64), np.zeros(len(p), np.int64)
    if numba:
        _nearest_two(p, entries, kinds, near, least, second)
        return near, least, second
    for at in range(0, len(p), 16384):
        d = distances(p[at:at + 16384], entries, kinds)
        n = d.argmin(1)
        rows = np.arange(len(d))
        near[at:at + 16384], least[at:at + 16384] = n, d[rows, n]
        d[rows, n] = 1 << 30
        second[at:at + 16384] = d.min(1)
    return near, least, second


def distances(p, entries, kinds):
    """[points, entries]; what a point may not take is far away."""
    q = p[:, None, :3] - entries[None, :, :3]
    e = p[:, None, 3:] - entries[None, :, 3:]
    d = (q * q + (q - e) * (q - e)).sum(-1) >> 1
    allowed = (kinds != UNUSED) & ((p[:, 3] < 4080)[:, None] | (kinds == SOLID)[None])
    return np.where(allowed, d, 1 << 30)


if numba:
    @numba.njit(parallel=True)
    def _nearest_two(p, entries, kinds, near, least, second):
        for i in numba.prange(len(p)):
            a = b = 1 << 30
            k = 0
            for j in range(len(entries)):
                if kinds[j] == 0 or (p[i, 3] == 4080 and kinds[j] != 2):
                    continue
                e, d = p[i, 3] - entries[j, 3], 0
                for c in range(3):
                    q = p[i, c] - entries[j, c]
                    d += q * q + (q - e) * (q - e)
                d >>= 1
                if d < a:
                    b, a, k = a, d, j
                elif d < b:
                    b = d
            near[i], least[i], second[i] = k, a, b


def isqrt(v):
    r = np.sqrt(v.astype(np.float64)).astype(np.int64)
    r -= r * r > v
    return r + ((r + 1) * (r + 1) <= v)


def top12(v):
    """v with its 12 highest bits only: a product of two such numbers is exact in a 32-bit float."""
    s = np.maximum(0, np.array([int(x).bit_length() for x in v], np.int64) - 12)
    return (v >> s) << s


def step(p, w, entries, kinds, bound, colours, mode, quality):
    """One round: every point to its entry, every entry to the mean of its points; mode: 'mean', 'split' or 'move'."""
    coarse = bound < 16
    entries_now, kinds_now = entries[:bound], kinds[:bound]
    s, v, needed = np.zeros((bound, 4), np.int64), np.zeros((bound, 4), np.int64), np.zeros(bound, bool)

    def part(weight, value):
        return (weight * (np.minimum(value, 65535) >> 3) + 2) >> 2 if coarse else weight * np.minimum(value, 4095)

    near, least, second = nearest_two(p, entries_now, kinds_now)

    def add(values):
        return np.array([int(x) for x in np.bincount(near, values, bound)], np.int64)       # exact: sums stay far below 2^53

    n = add(w)
    for c in range(4):
        s[:, c] = add(w * p[:, c])
        v[:, c] = add(part(w, (p[:, c] - entries_now[near, c]) ** 2 >> 8))
    lonely = second >= 1 << 30
    removal = add(np.where(lonely, 0, part(w, (second - least) >> 8)))
    needed[near[lonely & (w > 0)]] = True
    assert max(n.max(), s.max(), v.max(), removal.max()) < 1 << 32

    # update
    some = np.maximum(n, 1)[:, None]
    mean = np.where(n[:, None] > 0, (s + some // 2) // some, entries_now)
    mean[kinds_now == SOLID, 3] = 4080
    fixed = (kinds_now == CLEAR) | (kinds_now == UNUSED)
    mean[fixed] = entries_now[fixed]
    scale = 512 if coarse else 16
    var = v // some * scale + v % some * scale // some - ((mean - entries_now) ** 2 >> 4)
    var = np.where((n[:, None] > 0) & ~fixed[:, None], np.maximum(var, 0), 0)
    axis = var.argmax(1)
    largest = var[np.arange(bound), axis]
    spread = np.maximum(1, isqrt(largest << 4))
    gain = top12(n).astype(np.float32) * top12(largest).astype(np.float32)
    removal = np.where(needed | (kinds_now == CLEAR), NEVER, removal)
    if kinds_now[0] == SOLID:
        removal[0] = NEVER      # opaque pixels always have an entry
    entries[:bound] = mean
    quality[0], quality[1] = [int(x) for x in n], [int(x) for x in np.minimum(65535, var[:, :3].sum(1))]

    def child(j, to):
        c, k = mean[j].copy(), kinds_now[j]
        if k == SOLID and axis[j] == 3:
            k = FREE
            c[3] = max(0, 4080 - 2 * spread[j])
        else:
            c[axis[j]] = min(4080, c[axis[j]] + spread[j])
            entries[j, axis[j]] = max(0, mean[j, axis[j]] - spread[j])
        entries[to], kinds[to] = c, k

    dear = np.empty(bound, np.int64)
    dear[np.argsort(-gain, kind="stable")] = np.arange(bound)
    if mode == "split":
        new = min(bound, colours - bound)
        for j in range(bound):
            if dear[j] < new and gain[j] > 0:
                child(j, bound + dear[j])
        return bound + new
    if mode == "move":
        moves = min(MOVES, bound // 4)
        by_worth = np.argsort(removal, kind="stable")
        cheap = np.empty(bound, np.int64)
        cheap[by_worth] = np.arange(bound)
        for j in range(bound):
            if dear[j] < moves and gain[j] > 0 and cheap[j] >= moves:
                a = by_worth[dear[j]]
                if dear[a] >= moves and removal[a] != NEVER and gain[j] > np.float32(8192) * np.float32(removal[a] >> 8):
                    child(j, a)
    return bound


def search(pictures, colours, threshold=-1):
    """The palette for pictures (RGBA8 arrays): uint8 [count, 4], ascending as 0xAARRGGBB, and how far ordered dithering goes, in sixteenths of a level."""
    quality = [[], []]      # of the last round: every entry's weight, and its variance (red, green and blue together, in sixteenths)
    total = sum(p.size // 4 for p in pictures)
    count_step = max(1, -(-total // MAX_COUNTED))
    points = [points_of(p, threshold) for p in pictures]
    mean, weight, clear, solid, free, counted = bins_of(np.concatenate([q[picked(len(q), count_step)] for q in points]))
    entries, kinds = np.zeros((256, 4), np.int64), np.zeros(256, np.int64)
    seeds = []
    if solid:
        seeds.append(((2040, 2040, 2040, 4080), SOLID))
    if clear and len(seeds) < colours:
        seeds.append(((0, 0, 0, 0), CLEAR))
    if free and len(seeds) < colours:
        seeds.append(((1020, 1020, 1020, 2040), FREE))
    if not seeds:
        return np.zeros((0, 4), np.uint8), 0
    for k, (value, kind) in enumerate(seeds):
        entries[k], kinds[k] = value, kind
    bound = len(seeds)
    if len(mean):
        while bound < colours:
            for r in range(SPLIT_ROUNDS):
                bound = step(mean, weight, entries, kinds, bound, colours, "split" if r == SPLIT_ROUNDS - 1 else "mean", quality)
        for r in range(MOVE_ROUNDS + REST_ROUNDS):
            step(mean, weight, entries, kinds, bound, colours, "move" if r < MOVE_ROUNDS else "mean", quality)
        sample_step = max(1, -(-counted * count_step // SAMPLES))      # (of the pixels that count)
        sample = np.concatenate([q[picked(len(q), sample_step)] for q in points])
        ones = (sample[:, 3] > 0).astype(np.int64)
        sample = np.maximum(sample, 0) * 16
        for r in range(PIXEL_MOVE_ROUNDS + PIXEL_ROUNDS):
            step(sample, ones, entries, kinds, bound, colours, "move" if r < PIXEL_MOVE_ROUNDS else "mean", quality)
    keys = []
    for k in range(bound):
        c = entries[k]
        if kinds[k] == UNUSED:
            continue
        if kinds[k] == SOLID:
            v = [min(255, (int(x) + 8) >> 4) for x in c[:3]] + [255]
        else:
            a = min(254, (int(c[3]) + 8) >> 4)
            v = [0, 0, 0, 0] if a == 0 else [min(255, (int(x) * 255 + int(c[3]) // 2) // int(c[3])) for x in c[:3]] + [a]
        keys.append(v[3] << 24 | v[0] << 16 | v[1] << 8 | v[2])
    keys = np.array(sorted(set(keys)), np.int64)
    # colours a step S apart have the variance S * S / 12, and dithering by up to S / 2 fills the gap: sqrt(3 * variance)
    weight = sum(quality[0])
    strength = math.isqrt(16 * sum(n * v for n, v in zip(*quality)) // weight) if weight else 0
    return np.stack([keys >> 16 & 255, keys >> 8 & 255, keys & 255, keys >> 24], -1).astype(np.uint8), strength


def premultiplied(palette):
    pal = palette.astype(np.int64)
    return np.concatenate([(pal[:, :3] * pal[:, 3:] + 127) // 255, pal[:, 3:]], 1)


def nearest(points, palette):
    """The palette's index for every point (8-bit premultiplied); opaque points take opaque entries if there are any; the lowest index wins a tie."""
    pm = premultiplied(palette)
    out = np.zeros(len(points), np.int64)
    opaque = pm[:, 3] == 255
    for at in range(0, len(points), 16384):
        p = points[at:at + 16384]
        q, e = p[:, None, :3] - pm[None, :, :3], p[:, None, 3:] - pm[None, :, 3:]
        d = (q * q + (q - e) * (q - e)).sum(-1) >> 1
        if opaque.any():
            d = np.where((p[:, 3] == 255)[:, None] & ~opaque[None], 1 << 30, d)
        out[at:at + 16384] = d.argmin(1)
    return out


BAYER = np.array([[0]])
for _ in range(3):
    BAYER = np.block([[4 * BAYER, 4 * BAYER + 2], [4 * BAYER + 3, 4 * BAYER + 1]])


def remap(rgba, palette, dither=0, strength=0):
    """The picture in the palette's colours (indices [height, width]); dither 1: ordered, 8 x 8, up to strength / 16 levels; 2: Floyd and Steinberg's error diffusion."""
    h, w = rgba.shape[:2]
    p = points_of(rgba, -1)
    if dither == 0:
        return nearest(p, palette).reshape(h, w)
    a = p[:, 3:]
    if dither == 1:
        y, x = np.mgrid[0:h, 0:w]
        t = ((2 * BAYER[y & 7, x & 7] - 63) * strength).reshape(-1, 1) * (a + (a >> 7))      # (alpha 255 counts as 256)
        q = p.copy()
        q[:, :3] = np.clip(p[:, :3] + (t + (1 << 17) >> 18), 0, a)
        q[p[:, 3] == 0] = 0
        return nearest(q, palette).reshape(h, w)
    pm = premultiplied(palette)
    p = p.reshape(h, w, 4)
    err, out = np.zeros((h + 1, w + 2, 4), np.int64), np.zeros((h, w), np.int64)
    for y in range(h):
        for x in range(w):
            v = p[y, x]
            alpha = v[3]
            if alpha == 0:
                out[y, x] = nearest(v[None], palette)[0]
                continue
            v = v + ((7 * err[y + 1, x] + 3 * err[y, x + 2] + 5 * err[y, x + 1] + err[y, x] + 8) >> 4)
            v[3] = 255 if alpha == 255 else min(max(v[3], 0), 254)
            v[:3] = np.clip(v[:3], 0, v[3])
            k = nearest(v[None], palette)[0]
            out[y, x] = k
            err[y + 1, x + 1] = v - pm[k]
    return out


if __name__ == "__main__":
    import sys
    from PIL import Image
    for path in sys.argv[2:]:
        im = np.asarray(Image.open(path).convert("RGBA"))
        pal, _ = search([im], int(sys.argv[1]))
        pts = points_of(im, -1)
        g = pts - premultiplied(pal)[nearest(pts, pal)]
        error = ((g[:, :3] ** 2).mean() + ((g[:, :3] - g[:, 3:]) ** 2).mean()) / 2
        print(path, len(pal), "colours,", round(10 * np.log10(65025 / max(error, 1e-9)), 3), "dB")

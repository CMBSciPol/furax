# /// script
# requires-python = '>=3.12'
# dependencies = ['numpy', 'pillow']
# ///
"""Build the SVG of the Furax logo.

Usage: uv run build.py [output.svg]   (default: ../assets/furax_logo.svg)

The letters come from font.py. The cubes and their colours were measured on the original
raster logo (original.jpg, and original_white.webp: its transparent version flattened on white).
"""

import json
import math
import sys
from itertools import pairwise
from pathlib import Path

import font
import numpy as np
from paths import bez_d, bez_sample, dp, fmt, poly_d, rounded_d
from PIL import Image, ImageDraw, ImageFilter

HERE = Path(__file__).resolve().parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / 'assets' / 'furax_logo.svg'
ORIG = np.array(Image.open(HERE / 'original_white.webp').convert('RGB')).astype(float)
JPG = np.asarray(Image.open(HERE / 'original.jpg').convert('RGB')).astype(float)
FRAME = json.loads((HERE / 'frame.json').read_text())
HH, WW = ORIG.shape[:2]

EX = np.array((0.815, -0.342))
EZ = np.array((-0.835, -0.517))
DN = np.array((0.0, 1.0))
INK = '#2e1b68'

# ------------------------------------------------------------------ cubes
TYPES = {  # (top, left, right) reference colours, used for classification and ordering
    'P': ((251, 143, 224), (106, 43, 184), (253, 116, 213)),
    'W': ((255, 255, 255), (69, 70, 199), (255, 255, 255)),
    'M': ((249, 166, 236), (74, 67, 200), (255, 255, 255)),
    'V': ((251, 157, 228), (104, 47, 187), (255, 255, 255)),
    'S': ((184, 178, 246), (86, 88, 206), (233, 236, 255)),
    'D': ((84, 82, 198), (74, 60, 182), (80, 72, 192)),
    'B': ((124, 140, 225), (96, 112, 216), (104, 120, 212)),
}
GRADS = {  # face gradients (top -> bottom) per type: top, left, right  (colours of original.jpg)
    'P': (('#f7a2e6', '#ee80da'), ('#7631bd', '#5f29b1'), ('#f57edb', '#ea6cd2')),
    'W': (('#c9c4fb', '#b0b0f5'), ('#5856cc', '#4345c3'), ('#c6cdf9', '#a6c3f6')),
    'M': (('#f8aeec', '#f190e2'), ('#5448c9', '#453ec1'), ('#bccbfa', '#a8c3f7')),
    'V': (('#f7b2ea', '#f39ee4'), ('#6c3cc2', '#5a34b8'), ('#c0cbfa', '#adc0f6')),
    'S': (('#c4bff8', '#aaa3f1'), ('#5d5fd2', '#4c4ec6'), ('#c9cdf9', '#b0bdf5')),
    'D': (('#5c48bc', '#4c36aa'), ('#4a2aa0', '#3e2290'), ('#5a4cc0', '#4c3eb2')),
    'B': (('#8f94ec', '#767ce0'), ('#5a52c8', '#4c44bc'), ('#8488e6', '#6e72da')),
}
HILITE = {  # (top/right edge, vertical edge, top/left edge)
    'P': ('#ffd4f4', '#ffa8e6', '#b77be6'),
    'W': ('#eceaff', '#dfe6ff', '#8d8fe8'),
    'M': ('#ffd2f6', '#dfe6ff', '#8d8fe8'),
    'V': ('#ffd2f6', '#dfe6ff', '#a273e0'),
    'S': ('#e4e2fc', '#d6dcfb', '#7d80e0'),
    'D': ('#7c6ad6', '#6a5ccc', '#5a46b8'),
    'B': ('#c0c2f6', '#a8aef0', '#7478dc'),
}

cubes = json.loads((HERE / 'cubes.json').read_text())
cols = json.loads((HERE / 'cubecols.json').read_text())
# cubes of cubes.json left out, and corrected (x, y, size, height), measured on original.jpg
DROP = {64, 66, 67, 69}
FIX = {
    65: (561, 762, 30, 30),  # under the R
    68: (245, 677, 30, 30),  # under the foot of the F
}
items = []
for i, (c, col) in enumerate(zip(cubes, cols)):
    if i in DROP:
        continue
    x, y, s, v = FIX.get(i, c)
    col = np.array(col, float).reshape(3, 3)
    if col[0][2] > col[0][0]:  # bluish (shaded) top: it is a white top in the shade
        col[0] = (255, 255, 255)
    w = np.array([0.6, 1.0, 1.0])
    best = min(
        'PWMV', key=lambda t: sum(w[k] * np.sum((col[k] - TYPES[t][k]) ** 2) for k in range(3))
    )
    items.append({'x': x, 'y': y, 's': s, 'v': v, 't': best, 'i': i})
# small lavender cube at the top, missed by the detection
items.append({'x': 309.2, 'y': 209.6, 's': 17.0, 'v': 16.4, 't': 'S', 'i': 999})


def cube_geom(s, v):
    C = np.zeros(2)
    o = C + v * DN
    A = o + s * EX
    B = C + s * EX
    E = B + s * EZ
    D = C + s * EZ
    F = o + s * EZ
    return C, o, A, B, E, D, F


def hexagon(c):
    _, o, A, B, E, D, F = cube_geom(c['s'], c['v'])
    off = np.array((c['x'], c['y']))
    return [tuple(p + off) for p in (o, A, B, E, D, F)]


def faces(c):
    C, o, A, B, E, D, F = cube_geom(c['s'], c['v'])
    off = np.array((c['x'], c['y']))
    T = lambda pts: [tuple(p + off) for p in pts]
    return {'top': T([C, B, E, D]), 'left': T([C, D, F, o]), 'right': T([C, o, A, B])}


# ------------------------------------------------------------------ letters
LET = font.build()
EXL = np.array((0.942, -0.335))
DEPTH = np.array((-95.0, -54.0))  # reference direction (ordering)
# F and X are two cube rows deep; U, R, A are exactly one row of them deep
DEPTHS = [
    np.array(d) for d in ((-103, -58), (-50.7, -28.7), (-50.2, -28.5), (-49.7, -28.3), (-98, -56))
]
TILE = 47.0
WXL = -DEPTH[0] / EXL[0]
WYL = WXL * EXL[1] + DEPTH[1]  # solves wx*EXL + wy*EY + DEPTH = 0 with EY = (0, -1)


def plane(p):
    a = p[0] / EXL[0]
    b = -(p[1] - a * EXL[1])
    return a, b


def lkey(p):
    a, b = plane(p)
    return WXL * a + WYL * b  # larger = deeper


def smooth_labels(info, lens, minlen=22):
    """Absorb short runs of edge labels into their longest neighbour (cyclic)"""
    info = list(info)
    n = len(info)
    for _ in range(50):
        start = next((k for k in range(n) if info[k] != info[k - 1]), None)
        if start is None:
            return info
        runs = []
        k = 0
        while k < n:
            i0 = (start + k) % n
            r = [i0]
            k += 1
            while k < n and info[(start + k) % n] == info[i0]:
                r.append((start + k) % n)
                k += 1
            runs.append(r)
        if len(runs) < 3:
            return info
        rl = [sum(lens[i] for i in r) for r in runs]
        vis = [info[r[0]][0] for r in runs]
        # a visible run next to a hidden one (e.g. the bottom of the U counter) is kept if not tiny
        short = [
            i
            for i in range(len(runs))
            if rl[i] < minlen
            and not (vis[i] and rl[i] >= 12 and not (vis[i - 1] and vis[(i + 1) % len(runs)]))
        ]
        if not short:
            return info
        i = min(short, key=lambda i: rl[i])
        a, b = (i - 1) % len(runs), (i + 1) % len(runs)
        lab = info[runs[a][0]] if rl[a] >= rl[b] else info[runs[b][0]]
        for j in runs[i]:
            info[j] = lab
    return info


strips = []
fronts = []
letter_d = []
for li, L in enumerate(LET):
    DL = DEPTHS[li]
    dd = ''
    for loop in L:
        segs = [tuple(np.array(c) for c in sg) for sg in loop['segs']]
        dd += bez_d(segs)
        S = dp(bez_sample(segs, 1.5), 0.35)
        fronts.append((loop['hole'], S))
        P = [np.array(p) for p in S]
        n = len(P)
        # outward normals: outer loops are clockwise on screen (y down) -> outward = (dy, -dx)
        info = []
        for k in range(n):
            p, q = P[k], P[(k + 1) % n]
            e = q - p
            ln = np.hypot(*e)
            nrm = np.array((e[1], -e[0])) / ln
            vis = float(np.dot(nrm, DEPTH)) > 1e-6
            na = nrm[0] / EXL[0]
            nb = -(nrm[1] - na * EXL[1])
            ang = math.degrees(math.atan2(nb, na)) % 360
            cls = 't' if (ang < 118 or ang > 300) else ('d' if ang < 160 else 's')
            info.append((vis, cls))
        info = smooth_labels(
            info,
            [np.hypot(*(P[(k + 1) % n] - P[k])) for k in range(n)],
            minlen=6 if loop['hole'] else 22,
        )
        # group consecutive visible edges with the same class
        start = next((k for k in range(n) if info[k] != info[k - 1]), 0)
        k = 0
        while k < n:
            idx = (start + k) % n
            vis, cls = info[idx]
            run = [idx]
            k += 1
            while k < n and info[(start + k) % n] == (vis, cls):
                run.append((start + k) % n)
                k += 1
            if not vis:
                continue
            pts = [P[j] for j in run] + [P[(run[-1] + 1) % n]]
            strips.append((cls, pts, DL))
    letter_d.append(dd)


def strip_poly(pts, DL):
    return [tuple(p) for p in pts + [p + DL for p in pts[::-1]]]


def sub_line(pts, cum, a, b):
    def at(s):
        k = int(np.searchsorted(cum, s, side='right')) - 1
        k = min(max(k, 0), len(pts) - 2)
        t = (s - cum[k]) / max(cum[k + 1] - cum[k], 1e-9)
        return pts[k] + t * (pts[k + 1] - pts[k])

    out = [at(a)] + [pts[k] for k in range(len(pts)) if a + 0.5 < cum[k] < b - 0.5] + [at(b)]
    return out


def inset(p, q, c, d):
    """Segment p-q moved by d toward point c, shortened by 4 px at both ends"""
    u = q - p
    ln = np.hypot(*u)
    if ln < 14:
        return None
    u = u / ln
    nrm = np.array((-u[1], u[0]))
    if np.dot(c - p, nrm) < 0:
        nrm = -nrm
    return [tuple(p + 6 * u + d * nrm), tuple(q - 6 * u + d * nrm)]


def strip_svg(cls, pts, DL):
    """The strip cut into rounded cube faces"""
    cum = np.concatenate([[0], np.cumsum([np.hypot(*(b - a)) for a, b in pairwise(pts)])])
    total = cum[-1]
    nd = 2 if np.hypot(*DL) > 100 else 1
    tile = max(TILE, 0.9 * np.hypot(*DL) / nd)
    nt = max(1, round(float(total / tile)))
    tiles, hls = [], []
    for i in range(nt):
        sub = sub_line(pts, cum, total * i / nt, total * (i + 1) / nt)
        for j in range(nd):
            f0, f1 = DL * j / nd, DL * (j + 1) / nd
            poly = [p + f0 for p in sub] + [p + f1 for p in sub[::-1]]
            c = np.mean(poly, axis=0)
            tiles.append(rounded_d([tuple(p) for p in poly], 5.5, 30))
            if cls == 't':
                # bright front edge, like the top/right edge of the free cubes
                a, b = total * i / nt, total * (i + 1) / nt
                if b - a > 18:
                    u = DL / np.hypot(*DL)
                    fe = sub_line(pts, cum, a + 6, b - 6)
                    hls.append(poly_d([tuple(p + f0 + 2.8 * u) for p in fe], close=False))
            else:
                e0 = (sub[0] + f0, sub[0] + f1)
                e1 = (sub[-1] + f0, sub[-1] + f1)
                e = min(e0, e1, key=lambda e: e[0][1] + e[1][1])
                h = inset(e[0], e[1], c, 2.2)
                if h:
                    hls.append(poly_d(h, close=False))
    return ''.join(tiles), ''.join(hls)


strip_items = []
for cls, pts, DL in strips:
    m = np.mean(pts, axis=0)
    strip_items.append((lkey(m), cls, pts, DL))
strip_items.sort(key=lambda s: -s[0])


def ray_depth(q, pts, DL):
    """Distance along -DL from q to the front edge polyline (None if no hit)"""
    ln = np.hypot(*DL)
    u = DL / ln
    best = None
    for p, p2 in pairwise(pts):
        e = p2 - p
        # q - s*u = p + w*e  ->  [ -u  -e ] [s w]^T = p - q
        M = np.array([[-u[0], -e[0]], [-u[1], -e[1]]])
        det = M[0, 0] * M[1, 1] - M[0, 1] * M[1, 0]
        if abs(det) < 1e-9:
            continue
        r = p - q
        sv = (r[0] * M[1, 1] - M[0, 1] * r[1]) / det
        w = (M[0, 0] * r[1] - M[1, 0] * r[0]) / det
        if -0.02 <= w <= 1.02 and -1 <= sv <= ln + 1:
            best = sv if best is None else min(best, sv)
    return best


def order_strips(items_):
    n_ = len(items_)
    masks = []
    for _, cls, pts, DL in items_:
        im = Image.new('1', (WW, HH), 0)
        ImageDraw.Draw(im).polygon([tuple(p) for p in pts + [p + DL for p in pts[::-1]]], fill=1)
        masks.append(np.asarray(im))
    rng = np.random.default_rng(0)
    before = {i: set() for i in range(n_)}  # before[i] = strips that must be drawn before i
    for i in range(n_):
        for j in range(i + 1, n_):
            ov = masks[i] & masks[j]
            ys, xs = np.nonzero(ov)
            if len(xs) < 30:
                continue
            sel = rng.choice(len(xs), min(25, len(xs)), replace=False)
            vi = vj = 0
            for k in sel:
                q = np.array((xs[k] + 0.5, ys[k] + 0.5))
                di = ray_depth(q, items_[i][2], items_[i][3])
                dj = ray_depth(q, items_[j][2], items_[j][3])
                if di is None or dj is None:
                    continue
                if di < dj - 0.5:
                    vi += 1
                elif dj < di - 0.5:
                    vj += 1
            if vi > vj:
                before[i].add(j)  # i nearer -> drawn after j
            elif vj > vi:
                before[j].add(i)
    order, done = [], set()
    while len(order) < n_:
        ready = [i for i in range(n_) if i not in done and before[i] <= done]
        if not ready:
            ready = [
                min((i for i in range(n_) if i not in done), key=lambda i: len(before[i] - done))
            ]
        k = ready[0]
        order.append(k)
        done.add(k)
    return [items_[k] for k in order]


strip_items = order_strips(strip_items)

# ------------------------------------------------------------------ letter mask (for ordering)
lmask = Image.new('L', (WW, HH), 0)
ld = ImageDraw.Draw(lmask)
lpred = Image.new('RGB', (WW, HH), (255, 255, 255))
lp = ImageDraw.Draw(lpred)
CLS_RGB = {'t': (250, 135, 225), 'd': (190, 80, 205), 's': (110, 52, 190)}
for _, cls, pts, DL in strip_items:
    back = [p + DL for p in pts[::-1]]
    ld.polygon([tuple(p) for p in pts + back], fill=2)
    lp.polygon([tuple(p) for p in pts + back], fill=CLS_RGB[cls])
for hole, pts in fronts:
    if not hole:
        ld.polygon([tuple(p) for p in pts], fill=1)
        lp.polygon([tuple(p) for p in pts], fill=(255, 255, 255))
for hole, pts in fronts:
    if hole:
        ld.polygon([tuple(p) for p in pts], fill=0)
LM = np.asarray(lmask)


def silhouette(letters):
    """Outer outlines swept along their extrusion (Minkowski sum with the depth segment)"""
    im = Image.new('1', (WW, HH), 0)
    d = ImageDraw.Draw(im)
    for li, L in enumerate(letters):
        DL = DEPTHS[li]
        for loop in L:
            if loop['hole']:
                continue
            P = [
                np.array(p)
                for p in bez_sample([tuple(np.array(c) for c in sg) for sg in loop['segs']], 1.5)
            ]
            d.polygon([tuple(p) for p in P], fill=1)
            d.polygon([tuple(p + DL) for p in P], fill=1)
            for p, q in zip(P, P[1:] + P[:1]):
                d.polygon([tuple(p), tuple(q), tuple(q + DL), tuple(p + DL)], fill=1)
    return np.asarray(im)


# the F stands to the right of its place in the original: no gap fillers in the area it left
# (elsewhere, the room left by a reshaped letter is filled by the cubes behind)
VACATED = silhouette(font.build([font.letter_F(font.F_U0_ORIGINAL)])) & ~silhouette(LET)
LP = np.asarray(lpred).astype(float)


# ------------------------------------------------------------------ ordering of cubes
def face_label(c, bbox):
    x0, y0, x1, y1 = bbox
    im = Image.new('L', (x1 - x0, y1 - y0), 0)
    d = ImageDraw.Draw(im)
    for k, name in enumerate(('top', 'left', 'right'), start=1):
        d.polygon([(px - x0, py - y0) for px, py in faces(c)[name]], fill=k)
    return np.asarray(im)


def bbox_of(c):
    h = np.array(hexagon(c))
    return (
        int(h[:, 0].min()) - 1,
        int(h[:, 1].min()) - 1,
        int(h[:, 0].max()) + 2,
        int(h[:, 1].max()) + 2,
    )


def pred_err(c, lab, region, x0, y0):
    ref = TYPES[c['t']]
    sub = ORIG[y0 : y0 + lab.shape[0], x0 : x0 + lab.shape[1]]
    lum = sub @ np.array([0.3, 0.59, 0.11]) / 255
    m = region & (lum > 0.22)
    if m.sum() < 8:
        return None
    pred = np.zeros_like(sub)
    for k in range(3):
        pred[lab == k + 1] = ref[k]
    return float(np.mean(np.abs(pred[m] - sub[m])) / 255)


def visible_over_letters(c, lab, region, x0, y0):
    """True if the original looks more like the cube than like the letter in `region`."""
    ref = TYPES[c['t']]
    sub = ORIG[y0 : y0 + lab.shape[0], x0 : x0 + lab.shape[1]]
    lum = sub @ np.array([0.3, 0.59, 0.11]) / 255
    m = region & (lum > 0.22)
    if m.sum() < 15:
        return None
    pred = np.zeros_like(sub)
    for k in range(3):
        pred[lab == k + 1] = ref[k]
    lpr = LP[y0 : y0 + lab.shape[0], x0 : x0 + lab.shape[1]]
    ec = np.mean(np.abs(pred[m] - sub[m]))
    el = np.mean(np.abs(lpr[m] - sub[m]))
    return ec < el


for c in items:
    x0, y0, x1, y1 = bbox_of(c)
    x0, y0 = max(0, x0), max(0, y0)
    lab = face_label(c, (x0, y0, x1, y1))
    sub = LM[y0:y1, x0:x1]
    on_front = visible_over_letters(c, lab, (lab > 0) & (sub == 1), x0, y0)
    on_extr = visible_over_letters(c, lab, (lab > 0) & (sub == 2), x0, y0)
    if on_front is not None:
        c['group'] = 'front' if on_front else ('mid' if on_extr else 'back')
    elif on_extr is not None:
        c['group'] = 'mid' if on_extr else 'back'
    else:
        base = 684 + (c['x'] - 255) * (532 - 684) / (870 - 255)
        c['group'] = 'back' if c['y'] + c['v'] < base - 30 else 'front'

# pairwise visibility tests
n = len(items)
after = {i: set() for i in range(n)}  # after[i] = cubes that must be drawn after i
for i in range(n):
    for j in range(i + 1, n):
        a, b = items[i], items[j]
        ba, bb = bbox_of(a), bbox_of(b)
        x0, y0 = max(ba[0], bb[0], 0), max(ba[1], bb[1], 0)
        x1, y1 = min(ba[2], bb[2]), min(ba[3], bb[3])
        if x1 <= x0 or y1 <= y0:
            continue
        la, lb = face_label(a, (x0, y0, x1, y1)), face_label(b, (x0, y0, x1, y1))
        ov = (la > 0) & (lb > 0)
        if ov.sum() < 12:
            continue
        ea, eb = pred_err(a, la, ov, x0, y0), pred_err(b, lb, ov, x0, y0)
        if ea is None or eb is None:
            continue
        if ea < eb:
            after[j].add(i)  # a in front of b
        else:
            after[i].add(j)


# resolve cube/cube conflicts across groups when a cube can change layer without crossing a letter
RANK = ['back', 'mid', 'front']


def touches(c, vals):
    x0, y0, x1, y1 = bbox_of(c)
    x0, y0 = max(0, x0), max(0, y0)
    lab = face_label(c, (x0, y0, x1, y1))
    return int(np.sum((lab > 0) & np.isin(LM[y0:y1, x0:x1], vals))) > 20


def between(r0, r1):
    return [v for v, r in ((2, 0.5), (1, 1.5)) if r0 < r < r1]


for _ in range(6):
    changed = False
    for x in range(n):
        for k in list(after[x]):  # k is in front of x
            rk, rx = RANK.index(items[k]['group']), RANK.index(items[x]['group'])
            if rk >= rx:
                continue
            layers = between(rk, rx)
            if not touches(items[k], layers):
                items[k]['group'] = items[x]['group']
                changed = True
            elif not touches(items[x], layers):
                items[x]['group'] = items[k]['group']
                changed = True
    if not changed:
        break


def toposort(idx):
    idx = set(idx)
    indeg = {i: 0 for i in idx}
    for i in idx:
        for j in after[i] & idx:
            indeg[j] += 1
    order = []
    ready = sorted([i for i in idx if indeg[i] == 0], key=lambda i: items[i]['y'])
    while idx:
        if not ready:  # cycle: pick the highest cube on screen
            k = min(idx, key=lambda i: (indeg[i], items[i]['y']))
            ready = [k]
        k = ready.pop(0)
        if k not in idx:
            continue
        idx.discard(k)
        order.append(k)
        for j in after[k] & idx:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
        ready.sort(key=lambda i: items[i]['y'])
    return order


# cube 15 touches the foot of the F: behind the letter face
# cube 68 is under the F block: behind its extrusion too
GROUP = {15: 'mid', 68: 'back'}
for c in items:
    c['group'] = GROUP.get(c['i'], c['group'])

back = toposort([i for i in range(n) if items[i]['group'] == 'back'])
mid = toposort([i for i in range(n) if items[i]['group'] == 'mid'])
front = toposort([i for i in range(n) if items[i]['group'] == 'front'])

# ------------------------------------------------------------------ gap fillers
# the main connected component of the transparent original (the free cubes around are excluded)
main = Image.open(HERE / 'mass_mask.png').convert('L')
main = main.filter(ImageFilter.MinFilter(9)).filter(ImageFilter.MaxFilter(9))
MAIN = np.asarray(main) > 128
nw = Image.fromarray(((ORIG.min(-1) < 235) * 255).astype(np.uint8))
nw = nw.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(3))
NONWHITE = (np.asarray(nw) > 128) & MAIN
cov = Image.fromarray((LM > 0).astype(np.uint8) * 255)
cd = ImageDraw.Draw(cov)
for c in items:
    cd.polygon(hexagon(c), fill=255)
GAP = NONWHITE & (np.asarray(cov) == 0) & ~VACATED
fr3 = (0.2, 0.5, 0.8)
PAD = 70


def samples(s):
    pts = []
    for u in fr3:
        for v in fr3:
            pts += [s * (u * EX + v * EZ), s * (u * EX + v * DN), s * (u * EZ + v * DN)]
    C, o, A, B, E, D, F = cube_geom(s, s)
    hx = [o, A, B, E, D, F]
    for i in range(6):
        pts.append(0.92 * hx[i] + 0.08 * (C + s * (EX + EZ + DN) / 2))
    return pts


def shifted(Ap, d):
    dx, dy = round(float(d[0])), round(float(d[1]))
    return Ap[PAD + dy : PAD + dy + HH, PAD + dx : PAD + dx + WW]


fillers = []
SIZES = (24, 30, 36)
yy, xx = np.mgrid[0:HH, 0:WW]
LOWER = (yy > 495 - 0.334 * (xx - 250) + 10).astype(np.float32)  # below the top line of the text
for it in range(140):
    Gp = np.pad(GAP.astype(np.float32), PAD)
    Mp = np.pad(MAIN.astype(np.float32), PAD)
    best = (0, None)
    for sz in SIZES:
        pts = samples(sz)
        g = sum(shifted(Gp, p) for p in pts) / len(pts)
        m = sum(shifted(Mp, p) for p in pts) / len(pts)
        sc = g * (m > 0.9) * (sz / 36) ** 0.35
        if sz < 26:
            sc = sc * LOWER
        k = int(np.argmax(sc))
        if sc.flat[k] > best[0]:
            best = (float(sc.flat[k]), (k % WW, k // WW, sz))
    if best[0] < 0.36:
        break
    x, y, sz = best[1]
    f = {'x': x, 'y': y, 's': sz, 'v': sz}
    hx = hexagon(f)
    bb = bbox_of(f)
    fl = face_label(f, bb)
    gsub = GAP[bb[1] : bb[3], bb[0] : bb[2]]
    osub = ORIG[bb[1] : bb[3], bb[0] : bb[2]]
    lum = osub @ np.array([0.3, 0.59, 0.11]) / 255
    col = []
    for k in range(3):
        m = (fl == k + 1) & gsub & (lum > 0.25)
        if m.sum() < 5:
            m = (fl == k + 1) & (lum > 0.25)
        col.append(np.median(osub[m], 0) if m.sum() else np.array((120, 110, 220)))
    gi = Image.fromarray(GAP.astype(np.uint8) * 255)
    ImageDraw.Draw(gi).polygon(hx, fill=0)
    GAP = np.asarray(gi) > 0
    upper = y + sz < 495 - 0.334 * (x - 250) + 20
    f['t'] = min(
        'PWMVSB' if upper else 'WSBDPM',
        key=lambda t: sum(np.sum((col[k] - TYPES[t][k]) ** 2) for k in range(3)),
    )
    f['col'] = [list(map(int, c)) for c in col]
    fillers.append(f)
# second pass: original.jpg shows more cubes in the mass than the transparent original
JPGF = np.asarray(Image.fromarray(JPG.astype(np.uint8)).resize((WW, HH))).astype(float)
jr, jg, jb = JPGF[..., 0], JPGF[..., 1], JPGF[..., 2]
jbg = (jb > 225) & (jg > 195) & (jr > 165) & (jr < jg) & (np.abs(jg - jr) < 45)
jo = (
    Image.fromarray((~jbg * 255).astype(np.uint8))
    .filter(ImageFilter.MinFilter(5))
    .filter(ImageFilter.MaxFilter(5))
)
JOBJ = (np.asarray(jo) > 128) & (yy < 800)  # no dust
cov = Image.fromarray(((LM > 0) * 255).astype(np.uint8))
cd = ImageDraw.Draw(cov)
for c in items + fillers:
    cd.polygon(hexagon(c), fill=255)
COV = np.asarray(cov) > 0
GAPJ = JOBJ & ~COV & ~VACATED
SILJ = JOBJ | COV
n_first = len(fillers)
for it in range(80):
    Gp = np.pad(GAPJ.astype(np.float32), PAD)
    Mp = np.pad(SILJ.astype(np.float32), PAD)
    best = (0, None)
    for sz in (24, 30, 36, 42):
        pts = samples(sz)
        g = sum(shifted(Gp, p) for p in pts) / len(pts)
        m = sum(shifted(Mp, p) for p in pts) / len(pts)
        corners = np.minimum.reduce(
            [shifted(Mp, p) for p in pts[-6:]]
        )  # no corner outside the silhouette
        sc = g * (m > 0.86) * (corners > 0) * (sz / 36) ** 0.35
        k = int(np.argmax(sc))
        if sc.flat[k] > best[0]:
            best = (float(sc.flat[k]), (k % WW, k // WW, sz))
    if best[0] < 0.24:
        break
    x, y, sz = best[1]
    f = {'x': x, 'y': y, 's': sz, 'v': sz}
    gi = Image.fromarray(GAPJ.astype(np.uint8) * 255)
    ImageDraw.Draw(gi).polygon(hexagon(f), fill=0)
    GAPJ = np.asarray(gi) > 0
    f['t'] = 'B'
    fillers.append(f)
fillers.sort(key=lambda f: f['y'] + f['s'] * 0.5)

# ------------------------------------------------------------------ per-cube palettes sampled from the JPG
NPAL = int(__import__('os').environ.get('NPAL', 14))
LABF = np.zeros((HH, WW), np.int32)
allc = []


def stamp(c):
    allc.append(c)
    cid = len(allc)
    x0, y0, x1, y1 = bbox_of(c)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(WW, x1), min(HH, y1)
    fl = face_label(c, (x0, y0, x1, y1))
    sub = LABF[y0:y1, x0:x1]
    m = fl > 0
    sub[m] = 3 * cid + fl[m].astype(np.int32) - 1


for f in fillers:
    stamp(f)
for i in back:
    stamp(items[i])
LABF[LM > 0] = -1
for i in mid:
    stamp(items[i])
LABF[LM == 1] = -1
for i in front:
    stamp(items[i])
inner = LABF > 0
for dy, dx in ((2, 0), (-2, 0), (0, 2), (0, -2), (1, 1), (-1, -1), (1, -1), (-1, 1)):
    inner &= np.roll(LABF, (dy, dx), (0, 1)) == LABF
ys_, xs_ = np.nonzero(inner)
lb_ = LABF[ys_, xs_]
srt = np.argsort(lb_, kind='stable')
ys_, xs_, lb_ = ys_[srt], xs_[srt], lb_[srt]
bounds = np.searchsorted(lb_, np.arange(LABF.max() + 2))


def hex2rgb(h):
    return np.array([int(h[i : i + 2], 16) for i in (1, 3, 5)], float)


vecs, known = [], []
SHADE = (
    (1.03, 0.97),
    (1.02, 0.93),
    (0.97, 1.04),
)  # default top->bottom shading per face (top, left, right)
LUMW = np.array([0.3, 0.59, 0.11])
for ci, c in enumerate(allc, start=1):
    v, kn, meds = [], [], []
    for face in range(3):
        L = 3 * ci + face
        a, b = bounds[L], bounds[L + 1]
        if b - a < 14:
            meds.append(None)
            continue
        yy_, xx_ = ys_[a:b], xs_[a:b]
        col = JPG[yy_, xx_]
        y0_, y1_ = yy_.min(), yy_.max()
        up = yy_ <= y0_ + (y1_ - y0_) / 3
        lo = yy_ >= y1_ - (y1_ - y0_) / 3
        med = np.median(col, 0)
        c0 = np.median(col[up], 0) if up.sum() >= 6 else None
        c1 = np.median(col[lo], 0) if lo.sum() >= 6 else None
        if (
            c0 is None
            or c1 is None
            or np.linalg.norm(c0 - c1) > 30
            or np.abs(col - med).mean() > 28
        ):
            c0, c1 = med * SHADE[face][0], med * SHADE[face][1]
        meds.append((med, c0, c1))
    # consistency: the left face is the darkest one
    lum = [m[0] @ LUMW if m else None for m in meds]
    ok = True
    if lum[1] is not None and any(l is not None and l < lum[1] + 30 for l in (lum[0], lum[2])):
        ok = False
    for face in range(3):
        if meds[face] is None or not ok:
            v += [hex2rgb(h) for h in GRADS[c['t']][face]]
            kn.append(False)
        else:
            v += [meds[face][1], meds[face][2]]
            kn.append(True)
    vecs.append(np.concatenate(v))
    known.append(kn)
vecs = np.array(vecs)
use = np.array([any(k) for k in known])
MK = np.repeat(np.array(known, bool), 6, axis=1)  # mask per coordinate (3 faces x 2 stops x rgb)
X_, M_ = vecs[use], MK[use].astype(float)
full = np.where(M_.all(1))[0]
rng = np.random.default_rng(1)


def mdist(C):
    return np.array([((X_ - c_) ** 2 * M_).sum(1) / M_.sum(1) for c_ in C]).T


cent = [X_[full[rng.integers(len(full))]]]
for _ in range(NPAL - 1):
    d2 = mdist(cent).min(1)[full]
    cent.append(X_[full[rng.choice(len(full), p=d2 / d2.sum())]])
cent = np.array(cent)
for _ in range(60):
    asg = np.argmin(mdist(cent), 1)
    for k in range(NPAL):
        sel = asg == k
        if sel.any():
            w = M_[sel].sum(0)
            upd = (X_[sel] * M_[sel]).sum(0) / np.maximum(w, 1e-9)
            cent[k] = np.where(w > 0, upd, cent[k])
asg_all = np.full(len(allc), -1)
asg_all[use] = asg
PAL = {}
FACE_GRAD = (
    1.05,
    0.97,
    1.08,
    0.9,
    0.95,
    1.07,
)  # extra in-face shading (top, left, right: first/last stop)


def rgb2hex(c):
    c = np.clip(np.round(c), 0, 255).astype(int)
    return '#{:02x}{:02x}{:02x}'.format(*c)


def mix(a, b, t):
    return a + (b - a) * t


for k in range(NPAL):
    if not np.any(asg == k):
        continue
    cv = cent[k].reshape(6, 3) * np.array(FACE_GRAD)[:, None]
    top0, top1, l0, l1, r0, r1 = cv
    name = f'q{k}'
    GRADS[name] = (
        (rgb2hex(top0), rgb2hex(top1)),
        (rgb2hex(l0), rgb2hex(l1)),
        (rgb2hex(r0), rgb2hex(r1)),
    )
    W3 = np.array((255.0, 255, 255))
    HILITE[name] = (
        rgb2hex(mix(top0, W3, 0.55)),
        rgb2hex(mix(r0, W3, 0.45)),
        rgb2hex(mix(top0, l0, 0.5)),
    )
# cubes without a reliable sample: nearest palette by the mean visible colour (or by their type colours)
cmean = cent.reshape(-1, 3, 2, 3).mean(2)  # (k, face, rgb)
for ci, c in enumerate(allc):
    if asg_all[ci] >= 0:
        continue
    L0 = 3 * (ci + 1)
    nf = np.array([bounds[L0 + f + 1] - bounds[L0 + f] for f in range(3)], float)
    if nf.sum() >= 6:
        # palette that best explains the visible pixels, face by face
        dk = np.zeros(len(cmean))
        for f in range(3):
            if nf[f] < 5:
                continue
            a_, b_ = bounds[L0 + f], bounds[L0 + f + 1]
            med = np.median(JPG[ys_[a_:b_], xs_[a_:b_]], 0)
            dk += nf[f] * ((cmean[:, f] - med) ** 2).sum(-1)
        asg_all[ci] = int(np.argmin(dk))
        continue
    else:
        tgt = (
            np.array([hex2rgb(h) for f in GRADS[c['t']] for h in f])
            .reshape(3, 2, 3)
            .mean(1)
            .ravel()
        )
        cand = cmean.reshape(len(cmean), -1)
    asg_all[ci] = int(np.argmin(((cand - tgt) ** 2).sum(-1)))
# brightness nuance: compare the JPG luminance under each cube with its palette, use a lighter/darker variant
SHADOW = np.array((74.0, 42, 158))
LUMW_ = np.array([0.3, 0.59, 0.11])
variants = {}
for ci, (c, k) in enumerate(zip(allc, asg_all)):
    c['pal'] = f'q{k}' if k >= 0 else c['t']
    if k < 0:
        continue
    L0 = 3 * (ci + 1)
    nf = np.array([bounds[L0 + f + 1] - bounds[L0 + f] for f in range(3)], float)
    if nf.sum() < 30:
        continue
    a_, b_ = bounds[L0], bounds[L0 + 3]
    lj = JPG[ys_[a_:b_], xs_[a_:b_]].mean(0) @ LUMW_
    lp = ((cmean[k] * nf[:, None]).sum(0) / nf.sum()) @ LUMW_
    r = lj / max(lp, 1)
    lvl = 'd' if r < 0.88 else ('l' if r > 1.12 else '')
    if lvl:
        c['pal'] = f'q{k}{lvl}'
        variants[c['pal']] = (k, lvl)
for name, (k, lvl) in variants.items():
    base = [hex2rgb(h) for f in GRADS[f'q{k}'] for h in f]
    tgt, t = (SHADOW, 0.22) if lvl == 'd' else (np.array((255.0, 255, 255)), 0.16)
    cv = [mix(c_, tgt, t) for c_ in base]
    GRADS[name] = tuple((rgb2hex(cv[2 * f]), rgb2hex(cv[2 * f + 1])) for f in range(3))
    top0, l0, r0 = cv[0], cv[2], cv[4]
    W3 = np.array((255.0, 255, 255))
    HILITE[name] = (
        rgb2hex(mix(top0, W3, 0.55)),
        rgb2hex(mix(r0, W3, 0.45)),
        rgb2hex(mix(top0, l0, 0.5)),
    )
# backdrop cubes under the U: original.jpg is in shade there, which would make them all dark blue;
# they take the colours of the lit cubes around instead (lavender, pink tops, blue, pink)
ZONE = (270, 580, 520, 720)
zf = sorted(
    (f for f in fillers if ZONE[0] < f['x'] < ZONE[2] and ZONE[1] < f['y'] < ZONE[3]),
    key=lambda f: f['y'] + 0.3 * f['x'],
)
CYCLE = ('S', 'M', 'B', 'V', 'W', 'P')
for k, f in enumerate(zf):
    f['pal'] = CYCLE[k % len(CYCLE)]

# ------------------------------------------------------------------ svg
R0 = 40.0
C0, o0, A0, B0, E0, D0, F0 = cube_geom(R0, R0)
hexd = rounded_d([tuple(p) for p in (o0, A0, B0, E0, D0, F0)], 7.5)
sharp = poly_d([tuple(p) for p in (o0, A0, B0, E0, D0, F0)])
topd = poly_d([tuple(p) for p in (C0, B0, E0, D0)])
rightd = poly_d([tuple(p) for p in (C0, o0, A0, B0)])
defs = [f'<path id="hx" d="{hexd}"/>', '<clipPath id="k"><use href="#hx"/></clipPath>']
USED = sorted({c.get('pal', c['t']) for c in items + fillers})
for t in USED:
    gt, gl, gr = GRADS[t]
    for name, (c0, c1) in (('t', gt), ('l', gl), ('r', gr)):
        defs.append(
            f'<linearGradient id="{t}_{name}" x2="0" y2="1"><stop offset="0" stop-color="{c0}"/>'
            f'<stop offset="1" stop-color="{c1}"/></linearGradient>'
        )
    h1, h2, h3 = HILITE[t]
    hl = (
        f'<path stroke="{h1}" stroke-width="2.4" d="M{fmt(C0[0] + 1)} {fmt(C0[1])}L{fmt(B0[0] - 3)} {fmt(B0[1] + 1)}"/>'
        f'<path stroke="{h2}" stroke-width="1.8" d="M{fmt(C0[0] + 1)} {fmt(C0[1] + 2)}L{fmt(o0[0] + 1)} {fmt(o0[1] - 3)}"/>'
        f'<path stroke="{h3}" stroke-width="1.8" d="M{fmt(C0[0] - 1)} {fmt(C0[1] + 1)}L{fmt(D0[0] + 3)} {fmt(D0[1] + 2)}"/>'
    )
    soft = False
    defs.append(
        f'<g id="{t}"><g clip-path="url(#k)"><path fill="url(#{t}_l)" d="{sharp}"/>'
        f'<path fill="url(#{t}_t)" d="{topd}"/><path fill="url(#{t}_r)" d="{rightd}"/>{"" if soft else hl}</g>'
        f'<use href="#hx" class="{"o2" if soft else "o"}"/></g>'
    )


def cube_svg(c):
    k = c['s'] / R0
    if abs(c['v'] - c['s']) > 0.22 * c['s']:
        # flattened box: explicit geometry
        C, o, A, B, E, D, F = cube_geom(c['s'], c['v'])
        hx = rounded_d([tuple(p) for p in (o, A, B, E, D, F)], 7.5 * k)
        t = c.get('pal', c['t'])
        return (
            f'<g transform="translate({fmt(c["x"])} {fmt(c["y"])})">'
            f'<path fill="url(#{t}_l)" d="{hx}"/>'
            f'<path fill="url(#{t}_t)" d="{rounded_d([tuple(p) for p in (C, B, E, D)], 5 * k, 60)}"/>'
            f'<path fill="url(#{t}_r)" d="{rounded_d([tuple(p) for p in (C, o, A, B)], 5 * k, 60)}"/>'
            f'<path d="{hx}" fill="none" stroke="{INK}" stroke-width="{fmt(2.4 * k)}"/></g>'
        )
    return f'<use href="#{c.get("pal", c["t"])}" transform="translate({fmt(c["x"])} {fmt(c["y"])}) scale({k:.3f})"/>'


body = []
# dust
dust_c = (395, 838)
rng = np.random.default_rng(2)
dots = ''.join(
    f'<circle cx="{rng.uniform(0, 41):.0f}" cy="{rng.uniform(0, 41):.0f}" '
    f'r="{rng.choice((0.7, 0.9, 1.2))}"/>'
    for _ in range(60)
)
defs.append(
    f'<pattern id="dp" width="41" height="41" patternUnits="userSpaceOnUse" fill="#6f84dc">{dots}</pattern>'
)
defs.append(
    '<radialGradient id="dg"><stop offset=".3" stop-color="#fff"/><stop offset="1" stop-color="#000"/></radialGradient>'
)
dust = (
    f'<g transform="translate({dust_c[0]} {dust_c[1]}) rotate(-20)">'
    '<mask id="dm"><ellipse rx="215" ry="50" fill="url(#dg)"/></mask>'
    '<ellipse rx="215" ry="50" fill="url(#dp)" mask="url(#dm)"/></g>'
)
body.append(dust)
# dark wall behind the open side of the F (seen between and under its arms)
SHR = font.shadow_regions()
body += [
    f'<path fill="#3b2b8c" d="{bez_d([tuple(np.array(c) for c in sg) for sg in r["segs"]])}"/>'
    for r in SHR
    if r['kind'] == 'back'
]
# backdrop of the mass
body += [cube_svg(f) for f in fillers]
body += [cube_svg(items[i]) for i in back]

# letters
defs.append(
    '<linearGradient id="gt" gradientUnits="userSpaceOnUse" x1="0" y1="200" x2="0" y2="700">'
    '<stop offset="0" stop-color="#fd94e6"/><stop offset="1" stop-color="#f775d8"/></linearGradient>'
)
defs.append(
    '<linearGradient id="gs" gradientUnits="userSpaceOnUse" x1="0" y1="230" x2="0" y2="700">'
    '<stop offset="0" stop-color="#b84acd"/><stop offset=".25" stop-color="#7a34c4"/>'
    '<stop offset=".55" stop-color="#5a3cc4"/><stop offset="1" stop-color="#4747c8"/></linearGradient>'
)
defs.append(
    '<linearGradient id="gd" gradientUnits="userSpaceOnUse" x1="0" y1="230" x2="0" y2="700">'
    '<stop offset="0" stop-color="#d256d4"/><stop offset=".3" stop-color="#8c3ac8"/><stop offset=".7" stop-color="#5a40c6"/></linearGradient>'
)
sil = ''
parts = []
nshade = 0
for _, cls, pts, DL in strip_items:
    d, hls = strip_svg(cls, pts, DL)
    sil += poly_d(strip_poly(pts, DL))
    shade = ''
    ln = np.hypot(*(pts[-1] - pts[0]))
    if cls in 'ds' and ln > 30:
        # left faces in shade, darker along the letter edge (stronger on the X, under its arms)
        o0, o1 = ('.5', '.12') if np.array_equal(DL, DEPTHS[4]) else ('.3', '.06')
        e = (pts[-1] - pts[0]) / ln
        nrm = np.array((-e[1], e[0]))
        q = pts[0] + np.dot(DL, nrm) * nrm
        defs.append(
            f'<linearGradient id="xs{nshade}" gradientUnits="userSpaceOnUse" x1="{fmt(pts[0][0])}" '
            f'y1="{fmt(pts[0][1])}" x2="{fmt(q[0])}" y2="{fmt(q[1])}"><stop offset="0" stop-color="#1a0b45" '
            f'stop-opacity="{o0}"/><stop offset="1" stop-color="#1a0b45" stop-opacity="{o1}"/></linearGradient>'
        )
        shade = f'<path fill="url(#xs{nshade})" d="{poly_d(strip_poly(pts, DL))}"/>'
        nshade += 1
    parts.append(
        f'<path class="{cls}" d="{d}"/>'
        + shade
        + (f'<path class="h{cls}" d="{hls}"/>' if hls else '')
    )
front_d = ''.join(letter_d)
sil += front_d
body.append(f'<path d="{sil}" fill="{INK}" stroke="{INK}" stroke-width="5"/>')
body += parts
body += [cube_svg(items[i]) for i in mid]
# shade in the counters (F between its arms, R and A holes): dark at the top-left, fading downwards
MT = f'matrix({FRAME["ub"][0]:.4f} {FRAME["ub"][1]:.4f} 0 -1 {FRAME["O"][0]:.1f} {FRAME["O"][1]:.1f})'
for k, r in enumerate(r for r in SHR if r['kind'] == 'shadow'):
    (u0_, v0_), (u1_, v1_) = r['g']
    defs.append(
        f'<linearGradient id="sh{k}" gradientUnits="userSpaceOnUse" x1="{fmt(u0_)}" y1="{fmt(v0_)}" '
        f'x2="{fmt(u1_)}" y2="{fmt(v1_)}" gradientTransform="{MT}"><stop offset="0" stop-color="#1a0b45" '
        'stop-opacity=".78"/><stop offset=".5" stop-color="#1a0b45" stop-opacity=".4"/>'
        '<stop offset="1" stop-color="#1a0b45" stop-opacity=".06"/></linearGradient>'
    )
    body.append(
        f'<path fill="url(#sh{k})" d="{bez_d([tuple(np.array(c) for c in sg) for sg in r["segs"]])}"/>'
    )
# front faces: light vertical white -> light blue gradient per letter, inner rim, outline
# gradients along the cap height of the text plane (iso-lines parallel to the tilted baseline)
GT = f'gradientUnits="userSpaceOnUse" x1="0" y1="196" x2="0" y2="0" gradientTransform="{MT}"'
defs.append(
    f'<linearGradient id="lf" {GT}><stop offset="0" stop-color="#fff"/>'
    '<stop offset=".4" stop-color="#fff"/><stop offset=".55" stop-color="#eefbfe"/>'
    '<stop offset=".7" stop-color="#d0f2fc"/><stop offset=".85" stop-color="#afe7f9"/>'
    '<stop offset="1" stop-color="#94daf5"/></linearGradient>'
)
# rim: pink at the top -> lavender -> blue at the bottom (original.jpg)
defs.append(
    f'<linearGradient id="lr" {GT}><stop offset="0" stop-color="#e46cf0"/>'
    '<stop offset=".18" stop-color="#d08ef6"/><stop offset=".34" stop-color="#ae9ff4"/>'
    '<stop offset=".5" stop-color="#9fb1f5"/><stop offset=".75" stop-color="#90a9f3"/>'
    '<stop offset="1" stop-color="#869fe6"/></linearGradient>'
)
defs.append(f'<path id="lt" d="{front_d}"/>')
defs.append('<clipPath id="lc"><use href="#lt"/></clipPath>')
body.append('<g fill="url(#lf)">' + ''.join(f'<path d="{d}"/>' for d in letter_d) + '</g>')
body.append('<use href="#lt" fill="none" stroke="url(#lr)" stroke-width="9" clip-path="url(#lc)"/>')
body.append(f'<use href="#lt" fill="none" stroke="{INK}" stroke-width="2.6"/>')
body += [cube_svg(items[i]) for i in front]

style = (
    f'<style>.o{{fill:none;stroke:{INK};stroke-width:2.4}}.o2{{fill:none;stroke:#2e1b68;stroke-opacity:.75;stroke-width:1.8}}'
    '.t{fill:url(#gt)}.s{fill:url(#gs)}.d{fill:url(#gd)}'
    '.t,.s,.d{stroke:#2e1b68;stroke-width:1.7}'
    '.ht,.hs,.hd{fill:none;stroke-width:2.2}.ht{stroke:#ffd6f6;stroke-width:2.4}.hs{stroke:#a98be8;stroke-opacity:.8}.hd{stroke:#f1a2ec;stroke-opacity:.8}</style>'
)

# viewBox: tight bbox of the drawing
allp = [p for c in items for p in hexagon(c)]
allp += [tuple(p) for _, _, pts, DL in strip_items for p in pts + [q + DL for q in pts]]
xs = [p[0] for p in allp] + [dust_c[0] - 215, dust_c[0] + 215]
ys = [p[1] for p in allp] + [dust_c[1] + 60]
mx, my, Mx, My = min(xs) - 6, min(ys) - 6, max(xs) + 6, max(ys) + 6
svg = (
    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{fmt(mx)} {fmt(my)} {fmt(Mx - mx)} {fmt(My - my)}" '
    f'stroke-linejoin="round" stroke-linecap="round"><title>Furax</title>{style}<defs>{"".join(defs)}</defs>'
    f'{"".join(body)}</svg>\n'
)
OUT.write_text(svg)
print(f'{OUT}: {len(svg)} bytes, {len(items) + len(fillers)} cubes')

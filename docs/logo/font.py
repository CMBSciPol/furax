# /// script
# requires-python = '>=3.12'
# dependencies = ['numpy', 'pillow']
# ///
"""FURAX as a geometric rounded font.

Every letter is a set of closed polygons in the text plane (u along the baseline, v up, cap height H),
each vertex carrying a fillet radius. Fillets are circular arcs written as cubic Beziers; the outlines
are then mapped to the image by the affine frame of the slanted text plane (exact for Beziers).

Run it to print the gaps between neighbouring letters.
"""

import json
import math
from pathlib import Path

import numpy as np
from paths import area, bez_sample
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent

# ------------------------------------------------------------------ design parameters (text-plane px)
H = 196.0  # cap height
W = 44.0  # vertical stems
T = 40.0  # horizontal bars
WD = 36.0  # diagonal strokes (measured perpendicular to the stroke)
RO = 7.0  # outer corners
RI = 1.5  # inner corners

fr = json.loads((HERE / 'frame.json').read_text())
O = np.array(fr['O'])
UB = np.array(fr['ub'])
EY = np.array((0.0, -1.0))


def to_img(p):
    return O + p[0] * UB + p[1] * EY


def line_x(p, q, v):
    """U of the line p-q at height v"""
    t = (v - p[1]) / (q[1] - p[1])
    return p[0] + t * (q[0] - p[0])


def inter(p1, p2, q1, q2):
    p1, p2, q1, q2 = map(np.asarray, (p1, p2, q1, q2))
    d1, d2 = p2 - p1, q2 - q1
    den = d1[0] * d2[1] - d1[1] * d2[0]
    t = ((q1 - p1)[0] * d2[1] - (q1 - p1)[1] * d2[0]) / den
    return tuple(p1 + t * d1)


def hw(slope, wd=WD):
    """Horizontal width of a diagonal stroke of perpendicular width wd"""
    return wd * math.sqrt(1 + slope**2)


# ------------------------------------------------------------------ letters
F_M, F_TOP, F_MID = 113.0, 117.0, 97.0  # F: middle arm centre, lengths of the top and middle arms


def letter_F(u0):
    m = F_M
    top_r, mid_r = u0 + F_TOP, u0 + F_MID
    s = u0 + W
    return [
        [
            (u0, 0, RO),
            (s, 0, RO),
            (s, m - T / 2, RI),
            (mid_r, m - T / 2, RO),
            (mid_r, m + T / 2, RO),
            (s, m + T / 2, RI),
            (s, H - T, RI),
            (top_r, H - T, RO),
            (top_r, H, RO),
            (u0, H, RO),
        ]
    ]


def letter_U(u0, u1):
    R = (u1 - u0) / 2
    r = R - W
    return [
        [
            (u0, H, RO),
            (u0, 0, R),
            (u1, 0, R),
            (u1, H, RO),
            (u1 - W, H, RO),
            (u1 - W, W, r),
            (u0 + W, W, r),
            (u0 + W, H, RO),
        ]
    ]


def letter_R(u0, ub, foot_r, bb=64.0, band=40.0, vn=80.0, rf=RO):
    """D-shaped bowl and counter, leg curving down to a vertical foot.

    The bowl is a band of constant width: its outer right side is concentric with the half circle of the counter.
    """
    s = u0 + W
    foot_l = foot_r - 40.0
    xl_bb = s + 11.0  # the leg's left edge leaves the bowl here
    un = ub - 25.0  # notch between the leg and the bowl, at height vn
    vb = vn + 20.0  # end of the lower bowl edge rising from the notch
    top, bot = H - band, bb + T
    rr = (top - bot) / 2  # right side of the counter: a half circle (D)
    ci = ub - band
    ro = rr + band  # outer radius, same centre as the counter's half circle
    outer = [
        (u0, 0, RO),
        (s, 0, RO),
        (s, bb, RI),
        (xl_bb, bb, RI),
        (foot_l, 26.0, 110),
        (foot_l, 0, RO),
        (foot_r, 0, rf),
        (foot_r, 36.0, 130),
        (un, vn, RI),
        (ub, vb, ro - 4),
        (ub, H, ro),
        (u0, H, RO),
    ]
    hole = [(s, bot, RI), (s, top, RI), (ci, top, rr), (ci, bot, rr)]
    return [outer, hole]


def letter_A(f0, f1, a0, a1, cb, rf0=RO, rf1=RO):
    """Feet outer edges f0, f1 at v=0, apex flat top a0..a1, crossbar from cb to cb+T"""
    sl = (a0 - f0) / H
    sr = (f1 - a1) / H
    hl, hr = hw(sl), hw(sr)
    L0, L1 = (f0, 0), (a0, H)  # left leg, outer edge
    Li0 = (f0 + hl, 0)
    Li1 = (a0 + hl, H)  # left leg, inner edge
    R0, R1 = (f1, 0), (a1, H)
    Ri0 = (f1 - hr, 0)
    Ri1 = (a1 - hr, H)
    t0, t1 = cb, cb + T
    outer = [L0, Li0, (line_x(Li0, Li1, t0), t0), (line_x(Ri0, Ri1, t0), t0), Ri0, R0, R1, L1]
    rad = [rf0, RO, RI, RI, RO, rf1, RO, RO]
    apex = inter(Li0, Li1, Ri0, Ri1)
    hole = [(line_x(Li0, Li1, t1), t1), (line_x(Ri0, Ri1, t1), t1), apex]
    return [
        [(p[0], p[1], r) for p, r in zip(outer, rad)],
        [(p[0], p[1], r) for p, r in zip(hole, (RI, RI, 0.6))],
    ]


def letter_X(b0, b1, t0, t1, hc=0.0, rf0=RO, rf1=RO, wd1=WD, wd2=WD):
    r"""X with feet cut vertically.

    b0, b1: outer edges of the feet (extended to the baseline); t0, t1: outer edges of the top arms;
    hc: the feet ends are cut vertically up to this height; wd1, wd2: widths of the '/' and '\' strokes
    """
    # stroke '/' from bottom-left to top-right, stroke '\' from top-left to bottom-right
    # solve the horizontal width h of the strokes: slope = (t1 - h - b0) / H
    h = wd1
    for _ in range(20):
        h = hw((t1 - h - b0) / H, wd1)
    h2 = wd2
    for _ in range(20):
        h2 = hw((b1 - h2 - t0) / H, wd2)
    s1l = ((b0, 0), (t1 - h, H))
    s1r = ((b0 + h, 0), (t1, H))
    s2l = ((t0, H), (b1 - h2, 0))
    s2r = ((t0 + h2, H), (b1, 0))
    c0 = line_x(*s1l, hc)
    c1 = line_x(*s2r, hc)
    foot0 = [(c0, hc, RO), (c0, 0, rf0)] if hc > 0 else [(b0, 0, rf0)]
    foot1 = [(c1, 0, rf1), (c1, hc, RO)] if hc > 0 else [(b1, 0, rf1)]
    P = (
        foot0
        + [(b0 + h, 0, RO), inter(*s1r, *s2l) + (RI,), (b1 - h2, 0, RO)]
        + foot1
        + [
            inter(*s2r, *s1r) + (RI,),
            (t1, H, RO),
            (t1 - h, H, RO),
            inter(*s1l, *s2r) + (RI,),
            (t0 + h2, H, RO),
            (t0, H, RO),
            inter(*s2l, *s1l) + (RI,),
        ]
    )
    return [P]


F_U0 = 118
# where the F stands in the original image: the area it left is kept free of cubes
F_U0_ORIGINAL = 102
LETTERS = [
    letter_F(F_U0),
    letter_U(250, 367),
    letter_R(382, 497, 499.5, rf=4),
    letter_A(501, 630, 546, 586, 24, rf0=4, rf1=4),  # feet almost touching the R and the X
    # the slanted text plane thins '/' and thickens '\\' on screen (x0.85 and x1.11): partly compensated
    letter_X(620, 791, 631, 777, hc=20, rf0=4, wd1=40.0, wd2=33.2),
]


# ------------------------------------------------------------------ rounded polygon -> cubic Beziers
def arc_beziers(c, r, a0, a1):
    """Circular arc (centre c, radius r) from angle a0 to a1, split in pieces <= 90 deg"""
    n = max(1, math.ceil(abs(a1 - a0) / (math.pi / 2) - 1e-6))
    out = []
    for i in range(n):
        b0 = a0 + (a1 - a0) * i / n
        b1 = a0 + (a1 - a0) * (i + 1) / n
        k = 4 / 3 * math.tan((b1 - b0) / 4) * r
        p0 = c + r * np.array((math.cos(b0), math.sin(b0)))
        p3 = c + r * np.array((math.cos(b1), math.sin(b1)))
        t0 = np.array((-math.sin(b0), math.cos(b0)))
        t1 = np.array((-math.sin(b1), math.cos(b1)))
        out.append((p0, p0 + k * t0, p3 - k * t1, p3))
    return out


def rounded_loop(verts):
    P = [np.array(v[:2], float) for v in verts]
    R = [float(v[2]) for v in verts]
    n = len(P)
    d_in = [(P[i] - P[i - 1]) / np.hypot(*(P[i] - P[i - 1])) for i in range(n)]
    d_out = [d_in[(i + 1) % n] for i in range(n)]
    phi = [math.acos(max(-1.0, min(1.0, float(np.dot(d_in[i], d_out[i]))))) for i in range(n)]
    k = [R[i] * math.tan(phi[i] / 2) for i in range(n)]
    # an edge cannot hold more than its length of tangents
    for _ in range(3):
        for i in range(n):
            j = (i + 1) % n
            L = np.hypot(*(P[j] - P[i]))
            if k[i] + k[j] > L:
                f = L / (k[i] + k[j])
                k[i] *= f
                k[j] *= f
    segs = []
    ends = []
    for i in range(n):
        if phi[i] < 1e-3 or k[i] < 1e-3:
            ends.append((P[i], [], P[i]))
            continue
        r = k[i] / math.tan(phi[i] / 2)
        p1 = P[i] - d_in[i] * k[i]
        p2 = P[i] + d_out[i] * k[i]
        cr = d_in[i][0] * d_out[i][1] - d_in[i][1] * d_out[i][0]
        nrm = np.array((-d_in[i][1], d_in[i][0])) * (1 if cr > 0 else -1)
        c = p1 + nrm * r
        a0 = math.atan2(*(p1 - c)[::-1])
        a1 = math.atan2(*(p2 - c)[::-1])
        da = a1 - a0
        if cr > 0:
            da = da % (2 * math.pi)
        else:
            da = -((-da) % (2 * math.pi))
        ends.append((p1, arc_beziers(c, r, a0, a0 + da), p2))
    for i in range(n):
        start = ends[i - 1][2]
        end = ends[i][0]
        if np.hypot(*(end - start)) > 1e-6:
            segs.append((start, start + (end - start) / 3, start + 2 * (end - start) / 3, end))
        segs += ends[i][1]
    return segs


def shadow_regions():
    """Counters in shade (F between its arms, R and A holes) and a dark backdrop behind the open side of the F"""
    s = F_U0 + W
    top_r = F_U0 + F_TOP
    lo, hi = F_M + T / 2, H - T
    regs = [
        {
            'kind': 'shadow',
            'verts': [(s, lo, RI), (top_r, lo, 0), (top_r, hi, 0), (s, hi, RI)],
            'g': [(s, hi), (s + 0.35 * (top_r - s), lo)],
        },
        {'kind': 'back', 'verts': [(s, 45, 0), (252, 45, 0), (252, hi, 0), (s, hi, 0)], 'g': None},
    ]
    for loops in (LETTERS[2], LETTERS[3]):
        h = loops[1]
        us, vs = [p[0] for p in h], [p[1] for p in h]
        regs.append(
            {
                'kind': 'shadow',
                'verts': h,
                'g': [(min(us), max(vs)), (min(us) + 0.4 * (max(us) - min(us)), min(vs))],
            }
        )
    out = []
    for r in regs:
        segs = [tuple(to_img(p) for p in sg) for sg in rounded_loop(r['verts'])]
        out.append(
            {
                'kind': r['kind'],
                'g': r['g'],
                'segs': [[list(map(float, c)) for c in sg] for sg in segs],
            }
        )
    return out


def build(letters=LETTERS):
    """Outlines of the letters in image coordinates: per letter, a list of loops {'hole', 'segs'}"""
    out = []
    for loops in letters:
        res = []
        for k, verts in enumerate(loops):
            segs = rounded_loop(verts)
            segs = [tuple(to_img(p) for p in s) for s in segs]
            hole = k > 0
            pts = bez_sample(segs, 2)
            if (area(pts) < 0) != hole:
                segs = [(s[3], s[2], s[1], s[0]) for s in segs[::-1]]
            res.append({'hole': hole, 'segs': [[list(map(float, c)) for c in s] for s in segs]})
        out.append(res)
    return out


if __name__ == '__main__':
    out = build()
    masks = []
    for L in out:
        m = Image.new('L', (1024, 1024), 0)
        md = ImageDraw.Draw(m)
        for r in L:
            p = bez_sample([tuple(np.array(c) for c in s) for s in r['segs']], 1)
            md.polygon(p, fill=0 if r['hole'] else 255)
        masks.append(np.asarray(m) > 0)
    for i in range(5):
        for j in range(i + 1, 5):
            ov = (masks[i] & masks[j]).sum()
            if ov:
                print('OVERLAP', 'FURAX'[i], 'FURAX'[j], ov)
    outl = [
        np.array(bez_sample([tuple(np.array(c) for c in s) for s in L[0]['segs']], 0.3))
        for L in out
    ]
    for i in range(4):
        a, b = outl[i], outl[i + 1]
        d = np.hypot(a[:, None, 0] - b[None, :, 0], a[:, None, 1] - b[None, :, 1])
        k = np.unravel_index(np.argmin(d), d.shape)
        print(f'gap {"FURAX"[i]}-{"FURAX"[i + 1]}: {d[k]:.1f} px at {np.round(a[k[0]], 1)}')

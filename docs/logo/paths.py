"""Path helpers: polygon simplification, rounded polygons and cubic Beziers in SVG syntax."""

import math

import numpy as np


def area(poly):
    s = 0.0
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return s / 2


def dp(points, eps):
    """Douglas-Peucker on a closed polygon."""
    pts = np.asarray(points, float)
    # split the loop at the two farthest-apart points
    i0 = 0
    d = np.hypot(*(pts - pts[i0]).T)
    i1 = int(np.argmax(d))

    def rec(a, b, seg):
        if len(seg) <= 2:
            return [seg[0]]
        p, q = seg[0], seg[-1]
        v = q - p
        nv = np.hypot(*v) or 1e-9
        dist = np.abs(v[0] * (seg[:, 1] - p[1]) - v[1] * (seg[:, 0] - p[0])) / nv
        k = int(np.argmax(dist))
        if dist[k] > eps:
            return rec(a, k, seg[: k + 1]) + rec(k, b, seg[k:])
        return [seg[0]]

    first = np.vstack([pts[i0 : i1 + 1]])
    second = np.vstack([pts[i1:], pts[:1]])
    out = rec(0, 0, first) + rec(0, 0, second)
    return [tuple(p) for p in out]


def fmt(v):
    s = f'{v:.1f}'
    s = s.removesuffix('.0')
    return '0' if s == '-0' else s


def poly_d(poly, close=True):
    d = 'M' + ' '.join(f'{fmt(x)} {fmt(y)}' for x, y in poly)
    return d + ('Z' if close else '')


def rounded_d(poly, r, min_turn=20):
    """Closed path with corners (turn > min_turn degrees) rounded with radius ~r."""
    n = len(poly)
    P = [np.array(p, float) for p in poly]
    parts = []
    for i in range(n):
        a, b, c = P[i - 1], P[i], P[(i + 1) % n]
        u, w = b - a, c - b
        lu, lw = np.hypot(*u), np.hypot(*w)
        if lu < 1e-6 or lw < 1e-6:
            continue
        turn = math.degrees(math.acos(max(-1, min(1, np.dot(u, w) / lu / lw))))
        if turn < min_turn:
            parts.append(('L', b))
            continue
        k = min(r, 0.45 * lu, 0.45 * lw)
        p1 = b - u / lu * k
        p2 = b + w / lw * k
        parts.append(('L', p1))
        parts.append(('Q', b, p2))
    d = []
    for j, part in enumerate(parts):
        if part[0] == 'L':
            d.append(('M' if j == 0 else 'L') + f'{fmt(part[1][0])} {fmt(part[1][1])}')
        else:
            if j == 0:
                d.append(f'M{fmt(part[2][0])} {fmt(part[2][1])}')
            else:
                d.append(
                    f'Q{fmt(part[1][0])} {fmt(part[1][1])} {fmt(part[2][0])} {fmt(part[2][1])}'
                )
    return ''.join(d) + 'Z'


def _bez(ctrl, t):
    p0, p1, p2, p3 = ctrl
    mt = 1 - t
    return (
        (mt**3)[:, None] * p0
        + (3 * mt * mt * t)[:, None] * p1
        + (3 * mt * t * t)[:, None] * p2
        + (t**3)[:, None] * p3
    )


def bez_d(segs, close=True):
    p0 = segs[0][0]
    d = f'M{fmt(p0[0])} {fmt(p0[1])}'
    for _, c1, c2, p3 in segs:
        d += f'C{fmt(c1[0])} {fmt(c1[1])} {fmt(c2[0])} {fmt(c2[1])} {fmt(p3[0])} {fmt(p3[1])}'
    return d + ('Z' if close else '')


def bez_sample(segs, step=3.0):
    pts = []
    for ctrl in segs:
        ctrl = tuple(np.asarray(c, float) for c in ctrl)
        ln = sum(np.hypot(*(ctrl[i + 1] - ctrl[i])) for i in range(3))
        n = max(2, int(ln / step))
        t = np.linspace(0, 1, n, endpoint=False)
        pts += [tuple(p) for p in _bez(ctrl, t)]
    return pts

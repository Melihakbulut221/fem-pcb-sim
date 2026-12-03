"""Small 2-D geometry helpers shared by the importers and the rasteriser."""
from __future__ import annotations

import numpy as np


def rotate(x, y, deg):
    """Rotate counter-clockwise by ``deg`` degrees (y up)."""
    a = np.deg2rad(deg)
    c, s = np.cos(a), np.sin(a)
    return x * c - y * s, x * s + y * c


def arc_points(start, mid, end, include_ends=False, max_step_deg=7.5):
    """Sample the circular arc through three points.

    Returns the interior points (plus the two ends if ``include_ends``).
    """
    (x1, y1), (x2, y2), (x3, y3) = start, mid, end
    d = 2.0 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
    if abs(d) < 1e-12:                       # collinear: a straight line
        return [start, end] if include_ends else []
    s1, s2, s3 = x1 * x1 + y1 * y1, x2 * x2 + y2 * y2, x3 * x3 + y3 * y3
    cx = (s1 * (y2 - y3) + s2 * (y3 - y1) + s3 * (y1 - y2)) / d
    cy = (s1 * (x3 - x2) + s2 * (x1 - x3) + s3 * (x2 - x1)) / d
    r = np.hypot(x1 - cx, y1 - cy)
    a1 = np.arctan2(y1 - cy, x1 - cx)
    a2 = np.arctan2(y2 - cy, x2 - cx)
    a3 = np.arctan2(y3 - cy, x3 - cx)
    # choose the direction that passes through the mid point
    ccw = ((a2 - a1) % (2 * np.pi)) < ((a3 - a1) % (2 * np.pi))
    sweep = (a3 - a1) % (2 * np.pi) if ccw else -((a1 - a3) % (2 * np.pi))
    n = max(2, int(np.ceil(abs(np.rad2deg(sweep)) / max_step_deg)))
    ang = a1 + sweep * np.linspace(0.0, 1.0, n + 1)
    pts = [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in ang]
    pts[0], pts[-1] = tuple(start), tuple(end)
    return pts if include_ends else pts[1:-1]


def arc_center_points(cx, cy, r, a0_deg, a1_deg, max_step_deg=7.5):
    """Sample an arc given by centre, radius and start/end angle (CCW)."""
    sweep = (a1_deg - a0_deg) % 360.0 or 360.0
    n = max(2, int(np.ceil(sweep / max_step_deg)))
    ang = np.deg2rad(a0_deg + sweep * np.linspace(0.0, 1.0, n + 1))
    return [(cx + r * np.cos(t), cy + r * np.sin(t)) for t in ang]


def polygon_area(pts):
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def chain_loops(pieces, tol):
    """Join polylines end to end into closed loops (board outline, cut-outs).

    ``pieces`` is a list of (n, 2) arrays.  Returns closed loops as arrays
    without a repeated end point, largest area first.
    """
    todo = [np.asarray(p, dtype=float) for p in pieces if len(p) >= 2]
    loops = []
    while todo:
        cur = todo.pop(0)
        while True:
            if len(cur) > 2 and np.hypot(*(cur[0] - cur[-1])) <= tol:
                loops.append(cur[:-1])
                break
            best, best_d, flip = None, tol, False
            for k, p in enumerate(todo):
                d0 = np.hypot(*(p[0] - cur[-1]))
                d1 = np.hypot(*(p[-1] - cur[-1]))
                if d0 <= best_d:
                    best, best_d, flip = k, d0, False
                if d1 <= best_d:
                    best, best_d, flip = k, d1, True
            if best is None:
                break                       # open chain: drop it
            p = todo.pop(best)
            cur = np.vstack([cur, (p[::-1] if flip else p)[1:]])
    loops = [l for l in loops if len(l) >= 3]
    loops.sort(key=lambda l: -abs(polygon_area(l)))
    return loops

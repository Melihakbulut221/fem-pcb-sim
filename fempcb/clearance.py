"""Electrical clearance between nets at different voltages.

For every pair of nets with a voltage between them, the smallest
copper-to-copper distance on each layer is measured and compared with the
spacing IPC-2221B asks for at that voltage (table 6-1: column B1 for inner
layers, B4 for outer layers under solder mask, B2 for bare outer layers up
to 3050 m), or with a spacing given in the project.

Distances are taken between points placed every 0.1 mm along the edges of
the copper, so they are good to about 0.01 mm.  Only spacing on a layer is
checked: not creepage over a slot, not the distance through the dielectric.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase as _fn

import numpy as np
from scipy.spatial import cKDTree

from .layout.raster import rotate


def fnmatchcase(name, pattern):
    """Shell pattern, or the name itself (bus names like ``D[0]`` are not patterns)."""
    return name == pattern or _fn(name, pattern)


# upper voltage of each row, then the spacing in mm
_ROWS = (15, 30, 50, 100, 150, 170, 250, 300, 500)
_TABLE = {"B1": ((0.05, 0.05, 0.1, 0.1, 0.2, 0.2, 0.2, 0.2, 0.25), 0.0025),
          "B2": ((0.1, 0.1, 0.6, 0.6, 0.6, 1.25, 1.25, 1.25, 2.5), 0.005),
          "B4": ((0.05, 0.05, 0.13, 0.13, 0.4, 0.4, 0.4, 0.4, 0.8), 0.00305)}


def ipc2221_spacing(volts, column="B4"):
    """Minimum conductor spacing in metres of IPC-2221B table 6-1."""
    v = abs(float(volts))
    vals, per_volt = _TABLE[column]
    for top, mm in zip(_ROWS, vals):
        if v <= top:
            return mm * 1e-3
    return (vals[-1] + per_volt * (v - 500.0)) * 1e-3


@dataclass
class Spacing:
    net_a: str
    net_b: str
    volts: float
    layer: str
    distance: float           # m
    required: float           # m
    x: float = 0.0
    y: float = 0.0

    @property
    def margin(self):
        return self.distance - self.required


@dataclass
class ClearanceResult:
    spacings: list = field(default_factory=list)        # worst layer of each pair, smallest margin first
    warnings: list = field(default_factory=list)

    def summary(self, limit=20):
        out = [f"clearance: {len(self.spacings)} pairs of nets with a voltage between them come within reach"]
        for s in self.spacings[:limit]:
            out.append(f"  {s.net_a:<14} {s.net_b:<14} {s.volts:7.0f} V  {s.layer:<8} {s.distance * 1e3:6.3f} mm "
                       f"(needs {s.required * 1e3:.3f})  at ({s.x * 1e3:.1f}, {s.y * 1e3:.1f})")
        touch = sum(1 for s in self.spacings if s.distance < 1e-6)
        if touch:
            out.append(f"  {touch} of them touch or overlap: copper of two nets in one place is a short, "
                       "unless a pour is drawn without its clearances in this file")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _along(a, b, step):
    n = max(1, int(np.ceil(np.hypot(b[0] - a[0], b[1] - a[1]) / step)))
    f = np.linspace(0.0, 1.0, n + 1)[:, None]
    return np.asarray(a)[None, :] * (1 - f) + np.asarray(b)[None, :] * f


def _loop(pts, step):
    pts = np.asarray(pts, float)
    return np.vstack([_along(pts[k], pts[(k + 1) % len(pts)], step)[:-1] for k in range(len(pts))])


def _samples(layout, layer, nets, step):
    """net -> (points (n, 2), radius (n,)) of the copper edges of the layer."""
    out = {}

    def add(net, pts, r):
        e = out.setdefault(net, ([], []))
        e[0].append(np.atleast_2d(pts))
        e[1].append(np.full(len(np.atleast_2d(pts)), r))
    for t in layout.tracks:
        if t.layer == layer and t.net in nets:
            add(t.net, _along((t.x0, t.y0), (t.x1, t.y1), step), 0.5 * t.width)
    for p in layout.polygons:
        if p.layer == layer and p.net in nets and len(p.points) >= 3:
            add(p.net, _loop(p.points, step), 0.0)
            for h in p.holes:
                add(p.net, _loop(h, step), 0.0)
    span = {}
    for v in layout.vias:
        if v.net in nets:
            key = v.layers
            if key not in span:
                span[key] = set(layout.layers_between(*v.layers))
            if layer in span[key]:
                add(v.net, np.array([[v.x, v.y]]), 0.5 * v.size)
    copper = layout.copper_layers
    for p in layout.pads:
        if p.net not in nets or not (layer in p.layers or (p.drill > 0 and layer in copper)):
            continue
        if p.shape == "polygon" and p.points is not None:
            add(p.net, _loop(p.points, step), 0.0)
        elif p.shape == "circle":
            add(p.net, np.array([[p.x, p.y]]), 0.5 * p.w)
        elif p.shape == "oval":
            d = min(p.w, p.h)
            half = 0.5 * (max(p.w, p.h) - d)
            ex, ey = rotate(half if p.w >= p.h else 0.0, 0.0 if p.w >= p.h else half, p.rot)
            add(p.net, _along((p.x - ex, p.y - ey), (p.x + ex, p.y + ey), step), 0.5 * d)
        else:
            r = 0.25 * min(p.w, p.h) if p.shape == "roundrect" else 0.0     # the usual corner radius
            w, h = p.w - 2 * r, p.h - 2 * r
            cx, cy = rotate(np.array([-w, w, w, -w]) / 2, np.array([-h, -h, h, h]) / 2, p.rot)
            add(p.net, _loop(np.column_stack([p.x + cx, p.y + cy]), step), r)
    return {n: (np.vstack(a), np.concatenate(b)) for n, (a, b) in out.items()}


def check_clearance(layout, voltages, others=None, outer="coated", min_spacing=None, step=0.1e-3):
    """Smallest spacing between nets at different voltages.

    Parameters
    ----------
    voltages : dict
        Net name or shell pattern -> volts (the peak the net can reach).
    others : float, optional
        Voltage of every net that is not named; ``None`` leaves them out.
    outer : "coated" or "uncoated"
        Outer layers under solder mask (B4) or bare (B2).
    min_spacing : float, optional
        Required spacing in metres in place of the IPC table.
    """
    res = ClearanceResult()
    volts = {}
    for n in layout.nets:
        hit = [v for p, v in voltages.items() if fnmatchcase(n, p)]
        if hit:
            volts[n] = float(hit[0])
        elif others is not None:
            volts[n] = float(others)
    named = {n for n in layout.nets if any(fnmatchcase(n, p) for p in voltages)}
    for p in voltages:
        if not any(fnmatchcase(n, p) for n in layout.nets):
            res.warnings.append(f"no net matches {p!r}")
    copper = layout.copper_layers
    best = {}
    for layer in copper:
        column = "B1" if layer not in (copper[0], copper[-1]) else ("B4" if outer == "coated" else "B2")
        pts = _samples(layout, layer, set(volts), step)
        trees = {n: cKDTree(p) for n, (p, _) in pts.items()}
        names = sorted(pts)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                dv = abs(volts[a] - volts[b])
                if dv <= 0 or not (a in named or b in named):
                    continue
                need = min_spacing if min_spacing is not None else ipc2221_spacing(dv, column)
                (pa, ra), (pb, rb) = pts[a], pts[b]
                reach = 2.0 * need + ra.max() + rb.max() + step
                m = trees[a].sparse_distance_matrix(trees[b], reach, output_type="coo_matrix")
                if not m.nnz:
                    continue
                d = m.data - ra[m.row] - rb[m.col]
                k = int(np.argmin(d))
                dist = max(float(d[k]), 0.0)
                if dist > 2.0 * need:
                    continue
                qa, qb = pa[m.row[k]], pb[m.col[k]]
                s = Spacing(a, b, dv, layer, dist, need, float(0.5 * (qa[0] + qb[0])), float(0.5 * (qa[1] + qb[1])))
                key = (a, b)
                if key not in best or s.margin < best[key].margin:
                    best[key] = s
    res.spacings = sorted(best.values(), key=lambda s: s.margin)
    return res

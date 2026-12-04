"""End-to-end S-parameters of a routed net.

The tracks of the net are followed from one pad to another; every piece is
a transmission line with the cross-section it really has (from the impedance
scan), vias are series inductances, and the pieces are cascaded.  The result
is the insertion loss, return loss and delay of the route as drawn, and a
Touchstone file for a circuit simulator.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import dijkstra

from .zscan import ImpedanceScan

MU0 = 4e-7 * np.pi
C0 = 299792458.0


@dataclass
class Section:
    kind: str            # "line", "via", "bare" (track with no reference plane)
    layer: str
    length: float
    width: float = 0.0
    z0: float = np.nan
    eps_eff: float = np.nan


@dataclass
class NetPathResult:
    net: str
    start: str
    end: str
    freqs: np.ndarray = field(repr=False)
    s: np.ndarray = field(repr=False)             # (nf, 2, 2)
    sections: list = field(repr=False, default_factory=list)
    length: float = 0.0
    delay: float = 0.0
    z_ref: float = 50.0
    warnings: list = field(default_factory=list)

    def insertion_loss_db(self):
        return -20 * np.log10(np.maximum(np.abs(self.s[:, 1, 0]), 1e-30))

    def return_loss_db(self):
        return -20 * np.log10(np.maximum(np.abs(self.s[:, 0, 0]), 1e-30))

    def summary(self):
        vias = sum(s.kind == "via" for s in self.sections)
        bare = sum(s.length for s in self.sections if s.kind == "bare")
        z = [s.z0 for s in self.sections if s.kind == "line"]
        out = [f"net {self.net}: {self.start} to {self.end}, {self.length * 1e3:.1f} mm, {vias} vias, "
               f"delay {self.delay * 1e12:.0f} ps"
               + (f", Z0 {min(z):.1f} .. {max(z):.1f} ohm" if z else "")]
        if bare:
            out.append(f"  {bare * 1e3:.1f} mm has no reference plane (modelled as a bare wire)")
        il, rl = self.insertion_loss_db(), self.return_loss_db()
        for f in (0.1, 0.25, 0.5, 1.0):
            k = int(round(f * (len(self.freqs) - 1)))
            out.append(f"  {self.freqs[k] / 1e9:7.3f} GHz  insertion loss {il[k]:6.2f} dB   return loss {rl[k]:6.1f} dB")
        out.append(f"  worst return loss {rl.min():.1f} dB at {self.freqs[int(np.argmin(rl))] / 1e9:.3f} GHz")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _split_tracks(tracks, tol_scale=0.5):
    """Cut each track where another track of the net ends on it (T
    junctions).  Returns pieces as (track, (xa, ya), (xb, yb))."""
    pieces = []
    by_layer = {}
    for t in tracks:
        by_layer.setdefault(t.layer, []).append(t)
    for layer, ts in by_layer.items():
        ends = np.array([(t.x0, t.y0) for t in ts] + [(t.x1, t.y1) for t in ts])
        for t in ts:
            d = np.array([t.x1 - t.x0, t.y1 - t.y0])
            l2 = float(d @ d)
            cuts = [0.0, 1.0]
            if l2 > 0:
                u = ((ends - (t.x0, t.y0)) @ d) / l2
                foot = np.array([t.x0, t.y0]) + np.outer(np.clip(u, 0, 1), d)
                dist = np.hypot(*(ends - foot).T)
                tol = max(tol_scale * t.width, 2e-6)
                eps = tol / np.sqrt(l2)
                hit = (dist <= tol) & (u > eps) & (u < 1 - eps)
                cuts += list(u[hit])
            cuts = sorted(set(round(c, 9) for c in cuts))
            for a, b in zip(cuts[:-1], cuts[1:]):
                pieces.append((t, (t.x0 + a * d[0], t.y0 + a * d[1]), (t.x0 + b * d[0], t.y0 + b * d[1])))
    return pieces


def trace_path(layout, net, start, end):
    """Shortest route along the tracks and vias of ``net`` between two pads.

    Returns a list of ``("track", track, length, (x, y) of the middle)`` and
    ``("via", via, height)`` items in order.
    """
    pa = layout.find_pads(start, net)[0]
    pb = layout.find_pads(end, net)[0]
    tracks = [t for t in layout.tracks if t.net == net and t.length > 0]
    if not tracks:
        raise ValueError(f"net {net!r} has no tracks")
    pieces = _split_tracks(tracks)
    z = layout.layer_z()
    copper = layout.copper_layers
    nodes, index = [], {}

    def node(x, y, layer):
        key = (round(x * 1e6), round(y * 1e6), layer)
        if key not in index:
            index[key] = len(nodes)
            nodes.append((x, y, layer))
        return index[key]

    edges = []                                    # (a, b, weight, item)
    for t, a, b in pieces:
        na, nb = node(a[0], a[1], t.layer), node(b[0], b[1], t.layer)
        length = float(np.hypot(b[0] - a[0], b[1] - a[1]))
        edges.append((na, nb, length, ("track", t, length, (0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1])))))
    track_nodes = list(nodes)

    def near(x, y, layer, radius):
        return [k for k, (nx, ny, nl) in enumerate(track_nodes)
                if nl == layer and (nx - x) ** 2 + (ny - y) ** 2 <= radius**2]

    # track ends that touch without sharing a coordinate
    for k, (x, y, layer) in enumerate(track_nodes):
        for q in near(x, y, layer, 30e-6):
            if q > k:
                edges.append((k, q, 1e-9, None))
    for v in layout.vias:
        if v.net != net:
            continue
        span = layout.layers_between(*v.layers)
        stack = [node(v.x, v.y, f"via:{id(v)}:{l}") for l in span]
        for (la, na), (lb, nb) in zip(zip(span[:-1], stack[:-1]), zip(span[1:], stack[1:])):
            h = abs(z[lb] - z[la])
            edges.append((na, nb, h, ("via", v, h)))
        for l, nv in zip(span, stack):
            for q in near(v.x, v.y, l, 0.5 * v.size + 20e-6):
                edges.append((nv, q, 1e-9, None))
    ends = []
    for p in (pa, pb):
        n_pad = node(p.x, p.y, f"pad:{p.name}")
        radius = 0.5 * float(np.hypot(p.w, p.h)) + 20e-6
        hits = [q for l in p.layers if l in copper for q in near(p.x, p.y, l, radius)]
        if p.drill > 0:                                # plated hole: reaches every layer
            hits = [q for l in copper for q in near(p.x, p.y, l, radius)]
        if not hits:
            raise ValueError(f"no track of {net!r} ends on pad {p.name}")
        for q in hits:
            edges.append((n_pad, q, 1e-9, None))
        ends.append(n_pad)
    n = len(nodes)
    rows = [e[0] for e in edges]
    cols = [e[1] for e in edges]
    w = [e[2] for e in edges]
    g = sp.coo_matrix((w + w, (rows + cols, cols + rows)), shape=(n, n)).tocsr()
    dist, pred = dijkstra(g, directed=False, indices=ends[0], return_predecessors=True)
    if not np.isfinite(dist[ends[1]]):
        raise ValueError(f"{start} and {end} are not joined by tracks and vias of {net!r} alone "
                         "(the route may go through a copper pour)")
    lookup = {}
    for a, b, wt, item in edges:
        if item is not None:
            lookup[(a, b)] = lookup[(b, a)] = item
    path, k = [], ends[1]
    while k != ends[0]:
        prev = pred[k]
        item = lookup.get((prev, k))
        if item is not None:
            path.append(item)
        k = prev
    return path[::-1]


def net_sparams(layout, net, start, end, freqs, z_ref=50.0, refine=0.5, scan=None):
    """S-parameters of the route of ``net`` from pad ``start`` to pad ``end``."""
    freqs = np.atleast_1d(np.asarray(freqs, dtype=float))
    scan = scan or ImpedanceScan(layout, nets=[net], refine=refine)
    path = trace_path(layout, net, start, end)
    w = 2 * np.pi * freqs
    A = np.ones(len(freqs), complex)
    B = np.zeros(len(freqs), complex)
    C = np.zeros(len(freqs), complex)
    D = np.ones(len(freqs), complex)

    def cascade(a, b, c, d):
        nonlocal A, B, C, D
        A, B, C, D = A * a + B * c, A * b + B * d, C * a + D * c, C * b + D * d

    cache, sections, warnings = {}, [], []
    length = delay = 0.0
    for item in path:
        if item[0] == "via":
            _, v, h = item
            ind = MU0 / (2 * np.pi) * h * (np.log(4 * h / max(v.drill, 1e-5)) + 1.0)
            cascade(1.0, 1j * w * max(ind, 0.0), 0.0, 1.0)
            sections.append(Section("via", "", h))
            length += h
            continue
        _, t, ell, (mx, my) = item
        tl, refs = scan.line(t.layer, t.width, mx, my)
        length += ell
        if tl is None:                              # no plane: partial inductance of a flat wire
            th = layout.layer(t.layer).thickness
            ind = MU0 / (2 * np.pi) * ell * (np.log(2 * ell / (t.width + th)) + 0.5)
            cascade(1.0, 1j * w * max(ind, 0.0), 0.0, 1.0)
            sections.append(Section("bare", t.layer, ell, t.width))
            delay += ell / C0 * 1.8
            continue
        key = id(tl)
        if key not in cache:
            gz = [tl.gamma_z0(f) for f in freqs]
            cache[key] = (np.array([q[0] for q in gz]), np.array([q[1] for q in gz]))
        gamma, z0 = cache[key]
        ch, sh = np.cosh(gamma * ell), np.sinh(gamma * ell)
        cascade(ch, z0 * sh, sh / z0, ch)
        sections.append(Section("line", t.layer, ell, t.width, float(tl.z0), float(tl.eps_eff)))
        delay += ell * np.sqrt(tl.eps_eff) / C0
    if any(s.kind == "bare" for s in sections):
        warnings.append("part of the route has no reference plane; that part is a rough inductance only")
    if any(s.kind == "via" for s in sections):
        warnings.append("vias are a series inductance only: no stub, pad or anti-pad capacitance")
    den = A + B / z_ref + C * z_ref + D
    s = np.empty((len(freqs), 2, 2), complex)
    s[:, 0, 0] = (A + B / z_ref - C * z_ref - D) / den
    s[:, 1, 0] = 2.0 / den
    s[:, 0, 1] = 2.0 * (A * D - B * C) / den
    s[:, 1, 1] = (-A + B / z_ref - C * z_ref + D) / den
    return NetPathResult(net, start, end, freqs, s, sections, length, delay, z_ref, warnings)

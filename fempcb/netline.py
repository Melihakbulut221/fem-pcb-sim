"""End-to-end S-parameters of a routed net.

The tracks of the net are followed from one pad to another; every piece is
a transmission line with the cross-section it really has (from the impedance
scan), a via is a short coaxial line with the unused rest of its barrel
as an open stub, and the pieces are cascaded.  The result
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
EPS0 = 8.8541878128e-12


@dataclass
class Section:
    kind: str            # "line", "via", "bare" (track with no reference plane)
    layer: str
    length: float
    width: float = 0.0
    z0: float = np.nan
    eps_eff: float = np.nan


@dataclass
class ViaStub:
    x: float
    y: float
    length: float
    resonance: float     # quarter-wave frequency of the open stub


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
    stubs: list = field(default_factory=list)     # ViaStub of every via the route passes
    partner: str = None                           # other half, when this is a differential result
    skew: float = 0.0                             # delay of this route minus that of the partner, s
    length_n: float = 0.0
    eye: object = None                            # EyeResult, when a bit rate was given

    @property
    def worst_stub(self):
        """The longest via stub on the route (None when there is none)."""
        return max(self.stubs, key=lambda q: q.length) if self.stubs else None

    def insertion_loss_db(self):
        return -20 * np.log10(np.maximum(np.abs(self.s[:, 1, 0]), 1e-30))

    def return_loss_db(self):
        return -20 * np.log10(np.maximum(np.abs(self.s[:, 0, 0]), 1e-30))

    def summary(self):
        vias = sum(s.kind == "via" for s in self.sections)
        bare = sum(s.length for s in self.sections if s.kind == "bare")
        z = [s.z0 for s in self.sections if s.kind == "line"]
        zd = [2 * s.z0 for s in self.sections if s.kind == "pair"]
        out = [f"net {self.net}" + (f" with {self.partner} (differential, {self.z_ref:g} ohm)" if self.partner else "")
               + f": {self.start} to {self.end}, {self.length * 1e3:.1f} mm, {vias} vias, "
               f"delay {self.delay * 1e12:.0f} ps"
               + (f", Zdiff {min(zd):.1f} .. {max(zd):.1f} ohm" if zd else "")
               + (f", Z0 {min(z):.1f} .. {max(z):.1f} ohm" if z and not zd else "")]
        if self.partner:
            out.append(f"  skew inside the pair {self.skew * 1e12:+.1f} ps "
                       f"({(self.length - self.length_n) * 1e3:+.2f} mm of length)")
        if self.stubs:
            q = self.worst_stub
            out.append(f"  {len(self.stubs)} via stubs, longest {q.length * 1e3:.2f} mm at "
                       f"({q.x * 1e3:.1f}, {q.y * 1e3:.1f}) mm: quarter-wave resonance {q.resonance / 1e9:.1f} GHz")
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
    ``("via", via, height, layer, layer)`` items in order (one per pair of
    neighbouring copper layers the barrel is followed through).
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
            edges.append((na, nb, h, ("via", v, h, la, lb)))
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


def _partner_gap(tracks, t, mx, my, max_gap):
    """Edge-to-edge gap from the middle of track ``t`` to a parallel track of
    the other half of its pair (None when there is none within ``max_gap``)."""
    ux, uy = (t.x1 - t.x0) / t.length, (t.y1 - t.y0) / t.length
    best = None
    for q in tracks:
        if q.layer != t.layer:
            continue
        vx, vy = (q.x1 - q.x0) / q.length, (q.y1 - q.y0) / q.length
        if abs(ux * vy - uy * vx) > 0.09:                      # more than 5 degrees apart
            continue
        along = (mx - q.x0) * vx + (my - q.y0) * vy
        if not -0.25 * t.length <= along <= q.length + 0.25 * t.length:
            continue
        gap = abs((mx - q.x0) * vy - (my - q.y0) * vx) - 0.5 * (t.width + q.width)
        if 0 < gap <= max_gap and (best is None or gap < best):
            best = gap
    return best


def _odd_mode(tl, freqs):
    """Propagation constant and impedance of the odd mode of a solved pair."""
    gamma, z0 = np.empty(len(freqs), complex), np.empty(len(freqs), complex)
    for k, f in enumerate(freqs):
        R, L, G, C = tl.rlgc(f)
        wk = 2 * np.pi * f
        z = 0.5 * (R[0, 0] + R[1, 1]) - R[0, 1] + 1j * wk * (0.5 * (L[0, 0] + L[1, 1]) - L[0, 1])
        y = 0.5 * (G[0, 0] + G[1, 1]) - G[0, 1] + 1j * wk * (0.5 * (C[0, 0] + C[1, 1]) - C[0, 1])
        gamma[k], z0[k] = np.sqrt(z * y), np.sqrt(z / y)
    return gamma, z0


def pair_sparams(layout, net_p, net_n, start, end, freqs, z_ref=100.0, refine=0.5, scan=None,
                 start_n=None, end_n=None, **kw):
    """Differential S-parameters (Sdd) of a routed pair from the pad
    ``start`` to the pad ``end`` of ``net_p``.

    The route of ``net_p`` is followed; where the other half runs beside it
    the piece carries the odd mode of the coupled pair, elsewhere it is a
    single line.  The result is referred to ``z_ref`` differential.  The pads
    of ``net_n`` are taken on the same two parts unless given.  ``skew`` of
    the result is the delay of the P route minus that of the N route.
    """
    def other(spec):
        ref = spec.split(".")[0]
        pads = [p for p in layout.net_pads(net_n) if p.ref == ref]
        if not pads:
            raise ValueError(f"{net_n!r} has no pad on {ref}: name its ends with start_n and end_n")
        return f"{ref}.{pads[0].number}"
    scan = scan or ImpedanceScan(layout, refine=refine)
    rp = net_sparams(layout, net_p, start, end, freqs, 0.5 * z_ref, refine, scan, partner=net_n, **kw)
    rn = net_sparams(layout, net_n, start_n or other(start), end_n or other(end), freqs, 0.5 * z_ref, refine,
                     scan, partner=net_p, **kw)
    rp.partner, rp.z_ref = net_n, z_ref
    rp.skew = rp.delay - rn.delay
    rp.length_n = rn.length
    rp.stubs = rp.stubs + rn.stubs
    return rp


def net_sparams(layout, net, start, end, freqs, z_ref=50.0, refine=0.5, scan=None, antipad_clearance=0.2e-3,
                partner=None, pair_gap=None):
    """S-parameters of the route of ``net`` from pad ``start`` to pad ``end``.

    A via is a short coaxial line (the barrel inside its anti-pads, taken as
    the via pad plus ``antipad_clearance`` all round) between the layers the
    route uses; what is left of the barrel beyond them is an open stub.
    """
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
    mates = [q for q in layout.tracks if q.net == partner and q.length > 0] if partner else []
    coupled_len = 0.0
    length = delay = 0.0
    z_cu = layout.layer_z()
    diel = [l for l in layout.stackup if l.kind == "dielectric"]
    eps_via = (sum(l.thickness for l in diel) / sum(l.thickness / l.eps_r for l in diel)) if diel else 4.3
    stubs = []
    k = 0
    while k < len(path):
        item = path[k]
        k += 1
        if item[0] == "via":
            # the whole stay in one barrel: followed layers, and what hangs beyond them
            v, used = item[1], {item[3], item[4]}
            while k < len(path) and path[k][0] == "via" and path[k][1] is v:
                used |= {path[k][3], path[k][4]}
                k += 1
            zs = [z_cu[l] for l in used]
            ends = [z_cu[l] for l in v.layers]
            h = max(zs) - min(zs)
            d_in = max(v.drill, 50e-6)
            d_out = max(v.size, d_in) + 2 * antipad_clearance
            lg = np.log(d_out / d_in)
            z0v = np.sqrt(MU0 / (EPS0 * eps_via)) * lg / (2 * np.pi)       # barrel in its anti-pads as a coax
            beta = w * np.sqrt(eps_via) / C0
            for stub in (min(zs) - min(ends), max(ends) - max(zs)):       # open stub above, then below
                if stub > 20e-6:
                    cascade(1.0, 0.0, 1j * np.tan(beta * stub) / z0v, 1.0)
                    stubs.append(ViaStub(v.x, v.y, stub, C0 / (4 * stub * np.sqrt(eps_via))))
            cascade(np.cos(beta * h), 1j * z0v * np.sin(beta * h), 1j * np.sin(beta * h) / z0v, np.cos(beta * h))
            sections.append(Section("via", "", h, v.drill, float(z0v), float(eps_via)))
            length += h
            delay += h * np.sqrt(eps_via) / C0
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
        gap = _partner_gap(mates, t, mx, my, pair_gap or max(4 * t.width, 0.5e-3)) if mates else None
        if gap is not None:                         # beside its mate: the odd mode of the pair
            tl2 = scan._solve(t.layer, t.width, refs[0], refs[1], gap=max(round(gap / 5e-6) * 5e-6, 20e-6))
            key = id(tl2)
            if key not in cache:
                cache[key] = _odd_mode(tl2, freqs) + (tl2.pair(),)
            gamma, z0, pr = cache[key]
            z_nom, eps = float(pr["z_odd"]), float(pr["eps_odd"])
            coupled_len += ell
        else:
            key = id(tl)
            if key not in cache:
                gz = [tl.gamma_z0(f) for f in freqs]
                cache[key] = (np.array([q[0] for q in gz]), np.array([q[1] for q in gz]))
            gamma, z0 = cache[key][:2]
            z_nom, eps = float(tl.z0), float(tl.eps_eff)
        ch, sh = np.cosh(gamma * ell), np.sinh(gamma * ell)
        cascade(ch, z0 * sh, sh / z0, ch)
        sections.append(Section("pair" if gap is not None else "line", t.layer, ell, t.width, z_nom, eps))
        delay += ell * np.sqrt(eps) / C0
    if any(s.kind == "bare" for s in sections):
        warnings.append("part of the route has no reference plane; that part is a rough inductance only")
    if any(s.kind == "via" for s in sections):
        warnings.append(f"vias are a coaxial line with an assumed anti-pad {antipad_clearance * 1e3:.2f} mm "
                        "larger than the via pad all round; pad capacitance is left out")
    if partner and coupled_len < 0.5 * sum(q.length for q in sections if q.kind in ("line", "pair")):
        warnings.append(f"less than half of the route runs beside {partner}: the rest is taken as two single lines")
    den = A + B / z_ref + C * z_ref + D
    s = np.empty((len(freqs), 2, 2), complex)
    s[:, 0, 0] = (A + B / z_ref - C * z_ref - D) / den
    s[:, 1, 0] = 2.0 / den
    s[:, 0, 1] = s[:, 1, 0]                                  # a passive route is reciprocal (AD - BC = 1)
    s[:, 1, 1] = (-A + B / z_ref - C * z_ref + D) / den
    return NetPathResult(net, start, end, freqs, s, sections, length, delay, z_ref, warnings, stubs)

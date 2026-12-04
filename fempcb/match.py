"""Delay matching of groups of nets (a bus, a clock with its data, a pair).

The delay of a net is added up over its routed tracks, each segment at the
speed of its own cross-section (outer layers are faster than inner ones, so
equal lengths are not equal delays), plus the via barrels between the layers
its tracks change on.  A group passes when the spread between its slowest
and fastest net stays inside ``max_skew``.

The whole routed copper of a net is counted, so the numbers are meant for
point-to-point nets; nets with more than two pads are named in a warning.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatchcase as _fn

import numpy as np

from .zscan import ImpedanceScan

C0 = 299792458.0


def fnmatchcase(name, pattern):
    """Shell pattern, or the name itself (bus names like ``D[0]`` are not patterns)."""
    return name == pattern or _fn(name, pattern)


def on_via(t, v, slack=20e-6):
    """Where a track touches a via: the parameter 0..1 along the track, or None."""
    dx, dy = t.x1 - t.x0, t.y1 - t.y0
    l2 = dx * dx + dy * dy
    u = 0.0 if l2 <= 0 else min(1.0, max(0.0, ((v.x - t.x0) * dx + (v.y - t.y0) * dy) / l2))
    px, py = t.x0 + u * dx, t.y0 + u * dy
    return u if (px - v.x) ** 2 + (py - v.y) ** 2 <= (0.5 * v.size + slack) ** 2 else None


@dataclass
class NetDelay:
    net: str
    length: float            # routed track length, m
    via_length: float        # barrel length the signal runs through, m
    delay: float             # s
    layers: list
    vias: int = 0
    behind: float = 0.0      # s after the slowest net of the group (<= 0)
    add_length: float = 0.0  # track to add on its main layer to reach the slowest, m
    x: float = 0.0
    y: float = 0.0
    layer: str = None


@dataclass
class GroupResult:
    name: str
    nets: list                # NetDelay, slowest first
    max_skew: float = None    # s
    warnings: list = field(default_factory=list)

    @property
    def spread(self):
        return self.nets[0].delay - self.nets[-1].delay if self.nets else 0.0

    def summary(self):
        out = [f"{self.name}: {len(self.nets)} nets, spread {self.spread * 1e12:.1f} ps"
               + (f" (limit {self.max_skew * 1e12:g} ps)" if self.max_skew is not None else "")]
        for n in self.nets:
            out.append(f"  {n.net:<20}{n.length * 1e3:8.2f} mm {n.vias:2d} vias {n.delay * 1e12:8.1f} ps"
                       f"{n.behind * 1e12:8.1f} ps" + (f"   add {n.add_length * 1e3:.2f} mm" if n.add_length > 0 else ""))
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _via_runs(layout, net, tracks):
    """(height, x, y) of every via of ``net`` where tracks of two layers meet."""
    z = layout.layer_z()
    out = []
    for v in layout.vias:
        if v.net != net:
            continue
        zs = {z[t.layer] for t in tracks if t.layer in z and on_via(t, v) is not None}
        if len(zs) >= 2:
            out.append((max(zs) - min(zs), v.x, v.y))
    return out


def match_groups(layout, groups, scan_result=None, refine=0.5):
    """Delay spread of each group.

    ``groups`` is a list of dicts with ``nets`` (names or shell patterns),
    optional ``name`` and ``max_skew`` (seconds).  ``scan_result`` may be an
    impedance scan that already covers the nets.
    """
    pats = []
    for g in groups:
        ns = g["nets"]
        pats += [ns] if isinstance(ns, str) else list(ns)
    all_nets = layout.nets
    wanted = sorted({n for n in all_nets if n and any(fnmatchcase(n, p) for p in pats)})
    if wanted:                                              # every piece counts here, however short
        scan_result = ImpedanceScan(layout, nets=wanted, refine=refine, min_length=1e-9).run()
    segments = scan_result.segments if wanted else []
    segs = {}
    for s in segments:
        segs.setdefault(s.net, []).append(s)
    diel = [l.eps_r for l in layout.stackup if l.kind == "dielectric"] or [4.3]
    v_barrel = C0 / np.sqrt(float(np.mean(diel)))
    by_net = {}
    for t in layout.tracks:
        if t.net in wanted and t.length > 0:
            by_net.setdefault(t.net, []).append(t)
    out = []
    for k, g in enumerate(groups):
        ns = [g["nets"]] if isinstance(g["nets"], str) else list(g["nets"])
        names = [n for n in wanted if any(fnmatchcase(n, p) for p in ns)]
        res = GroupResult(g.get("name") or ", ".join(ns), [], g.get("max_skew"))
        multi = []
        for net in names:
            ss = segs.get(net, [])
            if not ss:
                res.warnings.append(f"{net} has no tracks")
                continue
            ref = [s for s in ss if s.kind != "none"]
            eps_mean = float(np.mean([s.eps_eff for s in ref])) if ref else float(np.mean(diel))
            delay = sum(s.length * np.sqrt(s.eps_eff if s.kind != "none" else eps_mean) for s in ss) / C0
            runs = _via_runs(layout, net, by_net.get(net, []))
            hv = sum(r[0] for r in runs)
            main = max(ss, key=lambda s: s.length)
            nd = NetDelay(net, sum(s.length for s in ss), hv, float(delay + hv / v_barrel),
                          sorted({s.layer for s in ss}), len(runs), x=main.x, y=main.y, layer=main.layer)
            nd._v = C0 / np.sqrt(main.eps_eff if main.kind != "none" else eps_mean)
            res.nets.append(nd)
            if len(layout.net_pads(net)) > 2:
                multi.append(net)
        res.nets.sort(key=lambda n: -n.delay)
        for n in res.nets:
            n.behind = n.delay - res.nets[0].delay
            n.add_length = float(-n.behind * n._v)
        if multi:
            res.warnings.append("more than two pads, the whole routed copper is counted: " + ", ".join(multi[:6])
                                + (", ..." if len(multi) > 6 else ""))
        if not res.nets:
            res.warnings.append("no net matched")
        out.append(res)
    return out

"""Return path at the vias of signal nets.

Where a signal changes layer its return current has to change plane with it.
If both layers look at the same plane nothing is needed.  If they look at two
planes of the same net, the return current needs a via of that net close to
the signal via; the distance to the nearest one is checked.  If the two
planes belong to different nets (ground and a supply), only a capacitor
between them can carry the return current, and the via is reported.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .zscan import ImpedanceScan


@dataclass
class ReturnVia:
    net: str
    x: float
    y: float
    layer_a: str
    layer_b: str
    plane_a: str              # reference layer of the track on layer_a
    plane_b: str
    net_a: str                # net of that plane at the via ("" when unknown)
    net_b: str
    distance: float = None    # to the nearest via joining the two planes (same net), m
    kind: str = "stitch"      # "stitch": same net, needs a via; "split": different nets, needs a capacitor


@dataclass
class ReturnViaResult:
    vias: list = field(default_factory=list)       # layer changes that change reference plane
    checked: int = 0                               # layer changes looked at
    same_plane: int = 0                            # of those, the ones that keep their plane
    unknown: int = 0                               # reference copper whose net could not be told
    warnings: list = field(default_factory=list)

    def of(self, net):
        return [v for v in self.vias if v.net == net]

    def summary(self, limit=20):
        out = [f"{self.checked} layer changes looked at: {self.same_plane} keep their reference plane, "
               f"{sum(v.kind == 'stitch' for v in self.vias)} need a return via, "
               f"{sum(v.kind == 'split' for v in self.vias)} change to a plane of another net"]
        far = sorted((v for v in self.vias if v.kind == "stitch"),
                     key=lambda v: -(v.distance if v.distance is not None else 1.0))
        for v in far[:limit]:
            d = "none on the board" if v.distance is None else f"{v.distance * 1e3:.2f} mm away"
            out.append(f"  {v.net:<16} ({v.x * 1e3:.1f}, {v.y * 1e3:.1f}) {v.layer_a} -> {v.layer_b}: "
                       f"nearest {v.net_a} via {d}")
        for v in [q for q in self.vias if q.kind == "split"][:limit]:
            out.append(f"  {v.net:<16} ({v.x * 1e3:.1f}, {v.y * 1e3:.1f}) {v.layer_a} -> {v.layer_b}: reference "
                       f"changes from {v.net_a or '?'} ({v.plane_a}) to {v.net_b or '?'} ({v.plane_b})")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def _inside(x, y, poly):
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    with np.errstate(divide="ignore", invalid="ignore"):
        cross = ((y0 > y) != (y1 > y)) & (x < x0 + (y - y0) * (x1 - x0) / (y1 - y0))
    return bool(cross.sum() % 2)


def _plane_net(layout, layer, x, y, boxes):
    """Net of the copper pour of ``layer`` under a point (the smallest one that holds it)."""
    best = None
    for p, (bx0, by0, bx1, by1, area) in boxes.get(layer, ()):
        if bx0 <= x <= bx1 and by0 <= y <= by1 and (best is None or area < best[0]) and _inside(x, y, p.points) \
                and not any(_inside(x, y, np.asarray(h)) for h in p.holes):
            best = (area, p.net)
    return best[1] if best else ""


def _plane_net_near(layout, layer, x, y, boxes, radius):
    """The same around a via: its own clearance hole is not part of the pour."""
    votes = {}
    for a in np.linspace(0.0, 2 * np.pi, 8, endpoint=False):
        n = _plane_net(layout, layer, x + radius * np.cos(a), y + radius * np.sin(a), boxes)
        if n:
            votes[n] = votes.get(n, 0) + 1
    return max(votes, key=votes.get) if votes else ""


def return_vias(layout, nets=None, scan=None, probe=0.8e-3):
    """Look at every layer change of the named nets (default: all routed nets)."""
    scan = scan or ImpedanceScan(layout, nets=nets)
    pick = ImpedanceScan(layout, nets=nets)
    res = ReturnViaResult()
    z = layout.layer_z()
    copper = layout.copper_layers
    boxes = {}
    for p in layout.polygons:
        if len(p.points) >= 3:
            lo, hi = p.points.min(0), p.points.max(0)
            boxes.setdefault(p.layer, []).append((p, (lo[0], lo[1], hi[0], hi[1], float(np.prod(hi - lo)))))
    by_net = {}
    for t in layout.tracks:
        if t.length > 0 and t.layer in z and pick._wanted(t.net):
            by_net.setdefault(t.net, []).append(t)
    # everything that joins planes: vias and plated holes, by net
    joins = {}
    for v in layout.vias:
        joins.setdefault(v.net, []).append((v.x, v.y, set(layout.layers_between(*v.layers))))
    for p in layout.pads:
        if p.drill > 0:
            joins.setdefault(p.net, []).append((p.x, p.y, set(copper)))
    for v in layout.vias:
        tracks = by_net.get(v.net)
        if not tracks:
            continue
        r2 = (0.5 * v.size + 20e-6) ** 2
        seen = {}
        for t in tracks:
            for (xa, ya), (xb, yb) in (((t.x0, t.y0), (t.x1, t.y1)), ((t.x1, t.y1), (t.x0, t.y0))):
                if (xa - v.x) ** 2 + (ya - v.y) ** 2 <= r2 and t.layer not in seen:
                    f = min(1.0, probe / t.length)                 # a little way along the track
                    seen[t.layer] = (xa + f * (xb - xa), ya + f * (yb - ya))
        if len(seen) < 2:
            continue
        layers = sorted(seen, key=copper.index)
        for la, lb in zip(layers[:-1], layers[1:]):
            res.checked += 1
            ra = {q for q in scan.refs_at(la, *seen[la]) if q}
            rb = {q for q in scan.refs_at(lb, *seen[lb]) if q}
            if not ra or not rb:
                continue                                           # no plane at all: the impedance scan says so
            if ra & rb:
                res.same_plane += 1
                continue
            pa, pb = min(((a, b) for a in ra for b in rb), key=lambda q: abs(z[q[0]] - z[q[1]]))
            ring = 0.5 * v.size + 0.6e-3
            na = _plane_net_near(layout, pa, v.x, v.y, boxes, ring)
            nb = _plane_net_near(layout, pb, v.x, v.y, boxes, ring)
            if (not na and not nb) or v.net in (na, nb):
                res.unknown += 1                                   # not a pour, or a pour of the net itself
                continue
            item = ReturnVia(v.net, v.x, v.y, la, lb, pa, pb, na, nb)
            if na and nb and na != nb:
                item.kind = "split"
            else:
                net = na or nb
                d = [np.hypot(x - v.x, y - v.y) for x, y, span in joins.get(net, ()) if pa in span and pb in span]
                item.distance = float(min(d)) if d else None
            res.vias.append(item)
    return res

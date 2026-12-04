"""Crosstalk between tracks that run side by side.

Every track segment of the victim nets is compared with the segments of
other nets on the same layer.  Where two run parallel within ``max_gap``, the
pair is solved as a coupled line on the board's own stackup, which gives the
backward and forward coupling coefficients.  Along a net the couplings to
one aggressor add up:

    near end:  k_b * min(1, 2 Td / tr)       (saturates at k_b)
    far end:   |k_f| * Td / tr               (grows with the coupled length)

with ``Td`` the delay of the coupled length and ``tr`` the rise time of the
aggressor.  The numbers are the noise on a matched victim as a fraction of
the aggressor's swing; the two tracks of a differential pair are not
aggressors of each other.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .zscan import ImpedanceScan, pair_partner

C0 = 299792458.0


@dataclass
class Coupling:
    victim: str
    aggressor: str
    layer: str
    length: float            # coupled length, m
    gap: float               # smallest edge-to-edge gap, m
    k_next: float            # largest backward coefficient along the run
    next: float              # near-end noise / aggressor swing
    fext: float              # far-end noise / aggressor swing
    x: float = 0.0           # middle of the closest piece
    y: float = 0.0

    @property
    def worst(self):
        return max(self.next, self.fext)


@dataclass
class CrosstalkResult:
    rise_time: float
    couplings: list = field(default_factory=list)      # sorted, worst first
    victims: list = field(default_factory=list)
    warnings: list = field(default_factory=list)

    def of(self, net):
        return [c for c in self.couplings if c.victim == net]

    def worst(self, net=None):
        cs = self.couplings if net is None else self.of(net)
        return cs[0] if cs else None

    def total(self, net):
        """Upper bound with every aggressor of ``net`` switching the same
        way at once: (sum of the near ends, sum of the far ends)."""
        cs = self.of(net)
        return float(sum(c.next for c in cs)), float(sum(c.fext for c in cs))

    def summary(self, limit=15):
        out = [f"crosstalk at {self.rise_time * 1e12:.0f} ps rise time: {len(self.couplings)} coupled pairs of nets "
               f"on {len(self.victims)} victim nets"]
        for c in self.couplings[:limit]:
            out.append(f"  {c.victim:<14} <- {c.aggressor:<14} {c.layer:<8} {c.length * 1e3:6.1f} mm at "
                       f"{c.gap * 1e3:.2f} mm  near end {100 * c.next:5.2f} %  far end {100 * c.fext:5.2f} %")
        if len(self.couplings) > limit:
            out.append(f"  ... {len(self.couplings) - limit} more")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


class CrosstalkScan:
    """Parallel-run crosstalk of the routed tracks of a layout.

    Parameters
    ----------
    nets : str or list, optional
        Shell-style patterns of the victim nets (default: every routed net).
    rise_time : float
        10-90 % rise time of the aggressors in seconds.
    max_gap : float
        Largest edge-to-edge distance that is looked at.
    min_length : float
        Shortest parallel run that counts.
    scan : ImpedanceScan, optional
        Shared scan (reference planes and solved cross-sections are reused).
    """

    def __init__(self, layout, nets=None, rise_time=1e-9, max_gap=0.5e-3, min_length=1e-3, max_angle=5.0,
                 scan=None, refine=0.5):
        self.layout = layout
        self.rise_time = float(rise_time)
        self.max_gap = float(max_gap)
        self.min_length = float(min_length)
        self.sin_max = float(np.sin(np.radians(max_angle)))
        self.victims = ImpedanceScan(layout, nets=nets)
        self.scan = scan or ImpedanceScan(layout, refine=refine)

    def run(self):
        lay = self.layout
        res = CrosstalkResult(self.rise_time)
        acc = {}
        no_plane = set()
        by_layer = {}
        for t in lay.tracks:
            if t.net and t.length > 0:
                by_layer.setdefault(t.layer, []).append(t)
        for layer, tracks in by_layer.items():
            a = np.array([(t.x0, t.y0) for t in tracks])
            b = np.array([(t.x1, t.y1) for t in tracks])
            w = np.array([t.width for t in tracks])
            ln = np.hypot(*(b - a).T)
            u = (b - a) / ln[:, None]
            nets = np.array([t.net for t in tracks])
            for k, t in enumerate(tracks):
                if not self.victims._wanted(t.net) or ln[k] < self.min_length:
                    continue
                partner = pair_partner(t.net, lay.nets)
                other = (nets != t.net) & (nets != partner)
                par = np.abs(u[:, 0] * u[k, 1] - u[:, 1] * u[k, 0]) <= self.sin_max
                idx = np.flatnonzero(other & par)
                if not len(idx):
                    continue
                # ends of the others along the victim's axis, and their distance from it
                sa = (a[idx] - a[k]) @ u[k]
                sb = (b[idx] - a[k]) @ u[k]
                lo = np.maximum(np.minimum(sa, sb), 0.0)
                hi = np.minimum(np.maximum(sa, sb), ln[k])
                run = hi - lo
                mid = 0.5 * (a[idx] + b[idx]) - a[k]
                dist = np.abs(mid[:, 0] * u[k, 1] - mid[:, 1] * u[k, 0])
                gap = dist - 0.5 * (w[idx] + w[k])
                hit = (run >= self.min_length) & (gap > 0) & (gap <= self.max_gap)
                for q in np.flatnonzero(hit):
                    j = idx[q]
                    s_mid = 0.5 * (lo[q] + hi[q])
                    x, y = a[k] + s_mid * u[k]
                    up, down = self.scan.refs_at(layer, x, y)
                    if up is None and down is None:
                        no_plane.add(t.net)
                        continue
                    width = 0.5 * (w[k] + w[j])
                    g = max(round(gap[q] / 10e-6) * 10e-6, 20e-6)        # 10 um steps keep the cache small
                    tl = self.scan._solve(layer, round(width / 10e-6) * 10e-6, up, down, gap=g)
                    p = tl.pair()
                    td = run[q] * np.sqrt(0.5 * (p["eps_odd"] + p["eps_even"])) / C0
                    e = acc.setdefault((t.net, tracks[j].net, layer),
                                       {"len": 0.0, "gap": np.inf, "kb": 0.0, "nx": 0.0, "fx": 0.0, "at": (x, y)})
                    e["len"] += run[q]
                    e["nx"] += abs(p["k_next"]) * 2 * td / self.rise_time
                    e["fx"] += abs(p["k_fext"]) * td / self.rise_time
                    e["kb"] = max(e["kb"], abs(float(p["k_next"])))
                    if gap[q] < e["gap"]:
                        e["gap"], e["at"] = float(gap[q]), (float(x), float(y))
        for (victim, aggressor, layer), e in acc.items():
            res.couplings.append(Coupling(victim, aggressor, layer, e["len"], e["gap"], e["kb"],
                                          float(min(e["nx"], e["kb"])), float(min(e["fx"], 1.0)), *e["at"]))
        res.couplings.sort(key=lambda c: -c.worst)
        res.victims = sorted({c.victim for c in res.couplings})
        if no_plane:
            res.warnings.append(f"{len(no_plane)} nets run beside others where there is no reference plane; "
                                "those runs are left out (" + ", ".join(sorted(no_plane)[:6])
                                + (", ..." if len(no_plane) > 6 else "") + ")")
        return res

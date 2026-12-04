"""Impedance scan of every routed track of a layout.

For each track segment the scan finds the reference planes actually present
above and below it, builds the matching cross-section from the board
stackup (microstrip, embedded microstrip, symmetric or offset stripline with
the real dielectric layers) and solves it with the 2-D field solver.  Equal
cross-sections are solved once.  Segments with no plane underneath, or that
run over a gap in their reference plane, are reported.
"""
from __future__ import annotations

import fnmatch
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.ndimage import uniform_filter

from .layout.raster import Grid, raster_layer
from .xsection import CrossSection

_PAIR = re.compile(r"^(.*?)(?:[_\-.]?)(P|N|\+|\-|DP|DN|DM)$", re.I)


@dataclass
class SegmentZ:
    net: str
    layer: str
    width: float
    length: float
    kind: str               # microstrip, stripline, none
    z0: float               # nan when there is no reference
    eps_eff: float
    gap: bool = False       # runs over a gap in the reference plane
    x: float = 0.0
    y: float = 0.0
    gap_len: float = 0.0    # metres of this segment over the gap
    refs: tuple = (None, None)


@dataclass
class NetZ:
    net: str
    length: float
    z_min: float
    z_max: float
    z_mean: float           # length weighted
    delay: float            # seconds, over the referenced length
    unreferenced: float     # metres without a reference plane
    gap_length: float       # metres over a reference gap
    layers: list
    widths: list
    z_diff: float = None
    partner: str = None
    geometry: tuple = None  # (layer, width, gap or None, (ref above, ref below)) of the main run

    def within(self, target, tol_percent):
        lo, hi = target * (1 - tol_percent / 100), target * (1 + tol_percent / 100)
        z0, z1 = (self.z_diff, self.z_diff) if self.z_diff is not None else (self.z_min, self.z_max)
        return lo <= z0 and z1 <= hi


@dataclass
class ZScanResult:
    nets: dict
    segments: list = field(repr=False)
    solved: int = 0
    warnings: list = field(default_factory=list)

    def summary(self, limit=25):
        out = [f"{len(self.nets)} nets scanned, {len(self.segments)} segments, "
               f"{self.solved} distinct cross-sections solved"]
        rows = sorted(self.nets.values(), key=lambda n: -n.length)[:limit]
        out.append(f"  {'net':<22}{'length':>9}{'Z0 min':>8}{'Z0 max':>8}{'Zdiff':>8}{'delay':>9}  notes")
        for n in rows:
            notes = []
            if n.unreferenced > 0:
                notes.append(f"{n.unreferenced * 1e3:.1f} mm without reference")
            if n.gap_length > 0:
                notes.append(f"{n.gap_length * 1e3:.1f} mm over a plane gap")
            zd = f"{n.z_diff:8.1f}" if n.z_diff is not None else f"{'':>8}"
            out.append(f"  {n.net:<22}{n.length * 1e3:7.1f}mm{n.z_min:8.1f}{n.z_max:8.1f}{zd}"
                       f"{n.delay * 1e12:7.0f}ps  {'; '.join(notes)}")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


def stack_sections(layout, layer, ref_up, ref_down):
    """Dielectric slabs between a copper layer and its reference layers.

    Returns ``(below, above)``, each a list of ``(thickness, eps_r, tand)``
    ordered away from the trace; ``above`` ends at the upper reference or the
    board surface.
    """
    stack = [l for l in layout.stackup]
    idx = next(k for k, l in enumerate(stack) if l.name == layer and l.kind == "copper")

    def walk(step, stop):
        out, k = [], idx + step
        while 0 <= k < len(stack):
            l = stack[k]
            if l.kind == "copper":
                if l.name == stop:
                    break
                out.append((l.thickness, None, None))        # buried copper layer without plane: resin
            else:
                out.append((l.thickness, l.eps_r, l.tand))
            k += step
        last = None
        fixed = []
        for t, er, td in out:
            if er is None:
                er, td = last if last else (4.3, 0.02)
            last = (er, td)
            fixed.append((t, er, td))
        return fixed

    return walk(+1, ref_down), walk(-1, ref_up)


def build_xsection(layout, layer, width, ref_up, ref_down, n=1, gap=None, sigma=5.8e7):
    """Cross-section of ``n`` traces of ``width`` on ``layer`` between the
    given reference layers (either may be ``None``)."""
    if ref_up is None and ref_down is None:
        raise ValueError("no reference plane")
    below, above = stack_sections(layout, layer, ref_up, ref_down)
    t = layout.layer(layer).thickness
    if ref_down is None:                 # only a plane above: turn the stack over
        below, above, ref_up, ref_down = above, below, ref_down, ref_up
    h_below = sum(s[0] for s in below)
    h_above = sum(s[0] for s in above)
    span = n * width + (n - 1) * (gap or 0.0)
    if ref_up is not None:               # stripline: planes on both sides
        b = h_below + t + h_above
        margin = 4.0 * b + span
        xs = CrossSection(span + 2 * margin, b, walls={"left": "pmc", "right": "pmc"}, sigma=sigma)
    else:
        margin = 10.0 * h_below + 2.0 * span
        air = 10.0 * h_below + 2.0 * span
        xs = CrossSection(span + 2 * margin, h_below + t + h_above + air, sigma=sigma)
    y = 0.0
    for th, er, td in reversed(below):   # stored away from the trace: draw from the plane up
        xs.add_dielectric(y, y + th, er, td)
        y += th
    y_trace = y
    y = y_trace
    first = True
    for idx, (th, er, td) in enumerate(above):
        # the resin of the layer above also fills the gaps beside the trace
        y0 = y if not first else y_trace
        y1 = y_trace + t + sum(s[0] for s in above[:idx + 1])
        xs.add_dielectric(y0, y1, er, td)
        y = y1
        first = False
    x0 = margin + width / 2
    names = ["sig"] if n == 1 else (["p", "n"] if n == 2 else [f"s{k + 1}" for k in range(n)])
    for k in range(n):
        xs.add_trace(names[k], x0 + k * (width + (gap or 0.0)), y_trace, width, t)
    return xs


def pair_partner(net, nets):
    """The other net of a differential pair named like one (``X_P`` /
    ``X_N``, ``X+`` / ``X-``, ``XDP`` / ``XDM``), or None."""
    m = _PAIR.match(net or "")
    if not m:
        return None
    pol = m.group(2).upper()
    want = ("N", "-", "DN", "DM") if pol in ("P", "+", "DP") else ("P", "+", "DP")
    for other in nets:
        if other != net:
            q = _PAIR.match(other)
            if q and q.group(1) == m.group(1) and q.group(2).upper() in want:
                return other
    return None


class ImpedanceScan:
    """Impedance of the routed tracks of a :class:`fempcb.layout.Layout`.

    Parameters
    ----------
    nets : str or list, optional
        Shell-style patterns of the nets to scan (default: every net with
        tracks that is not a plane net).
    min_length : float
        Ignore segments shorter than this.
    plane_fraction : float
        Copper coverage around a track that counts as a reference plane.
    """

    def __init__(self, layout, nets=None, min_length=0.2e-3, plane_fraction=0.75, refine=0.5,
                 pitch=0.25e-3):
        self.layout = layout
        self.patterns = [nets] if isinstance(nets, str) else nets
        self.min_length = min_length
        self.plane_fraction = plane_fraction
        self.refine = refine
        self.pitch = pitch
        self.slot_length = 3e-3      # a shorter loss of the planes under a track is a slot, not a new reference
        self._cache = {}

    def _wanted(self, net):
        if not net:
            return False
        if self.patterns is None:
            return True
        return any(net == p or fnmatch.fnmatchcase(net, p) for p in self.patterns)

    def _solve(self, layer, width, ref_up, ref_down, gap=None):
        key = (layer, round(width * 1e7), ref_up, ref_down, None if gap is None else round(gap * 1e7))
        if key not in self._cache:
            xs = build_xsection(self.layout, layer, width, ref_up, ref_down, n=1 if gap is None else 2, gap=gap)
            self._cache[key] = xs.solve(refine=self.refine)
        return self._cache[key]

    def prepare(self):
        """Rasterise the copper once: plane coverage around each point."""
        if getattr(self, "_grid", None) is None:
            lay = self.layout
            grid = Grid.for_layout(lay, self.pitch)
            win = max(3, int(round(1.5e-3 / self.pitch)) | 1)
            wl = max(3, int(round(0.6e-3 / self.pitch)) | 1)
            fills = {name: raster_layer(lay, name, grid) for name in lay.copper_layers}
            self._cover = {n: uniform_filter(f, size=win, mode="constant") for n, f in fills.items()}
            self._local = {n: uniform_filter(f, size=wl, mode="constant") for n, f in fills.items()}
            self._grid = grid
        return self._grid, self._cover, self._local

    def refs_at(self, layer, x, y):
        """Reference planes (above, below) seen by a track on ``layer`` at a point."""
        grid, cover, _ = self.prepare()
        copper = self.layout.copper_layers
        k = copper.index(layer)
        i, j = grid.cell(x, y)

        def find(step):
            q = k + step
            while 0 <= q < len(copper):
                if cover[copper[q]][i, j] >= self.plane_fraction:
                    return copper[q]
                q += step
            return None
        return find(-1), find(+1)

    def line(self, layer, width, x, y):
        """Solved transmission line of a track of ``width`` on ``layer`` at a
        point, with its references; ``(None, refs)`` when there is no plane."""
        up, down = self.refs_at(layer, x, y)
        if up is None and down is None:
            return None, (up, down)
        return self._solve(layer, width, up, down), (up, down)

    def run(self):
        lay = self.layout
        copper = lay.copper_layers
        grid, cover, local = self.prepare()
        warnings, segments = [], []

        def plane_at(name, x, y):
            i, j = grid.cell(x, y)
            return cover[name][i, j]

        for t in lay.tracks:
            if not self._wanted(t.net) or t.length < self.min_length or t.layer not in copper:
                continue
            k = copper.index(t.layer)
            # The reference planes are looked up all along the track, and the track is cut
            # where they change: a void under the middle or a plane that ends before the track
            # does must not decide for the whole length.
            ns = max(3, int(np.ceil(t.length / self.pitch)) + 1)
            f = np.linspace(0.0, 1.0, ns)
            ii = np.clip(((t.x0 + f * (t.x1 - t.x0) - grid.x0) / grid.pitch).astype(int), 0, grid.nx - 1)
            jj = np.clip(((t.y0 + f * (t.y1 - t.y0) - grid.y0) / grid.pitch).astype(int), 0, grid.ny - 1)

            def nearest(step):
                ref = np.full(ns, -1)
                j = k + step
                while 0 <= j < len(copper):
                    hit = (ref < 0) & (cover[copper[j]][ii, jj] >= self.plane_fraction)
                    ref[hit] = j
                    j += step
                return ref

            ups, downs = nearest(-1), nearest(+1)
            cuts = [0] + [q for q in range(1, ns) if ups[q] != ups[q - 1] or downs[q] != downs[q - 1]] + [ns]
            edge = np.concatenate([[0.0], 0.5 * (f[1:] + f[:-1]), [1.0]])     # each sample owns a share
            runs = [[a, b] for a, b in zip(cuts[:-1], cuts[1:])]
            short = 2.0 * self.pitch / max(t.length, 1e-12)                  # raster noise at a plane edge
            q = 0
            while len(runs) > 1 and q < len(runs):
                a, b = runs[q]
                if edge[b] - edge[a] < short:
                    if q > 0:
                        runs[q - 1][1] = b
                    else:
                        runs[1][0] = a
                    runs.pop(q)
                else:
                    q += 1
            # A short interruption between two runs on the same planes (a slot under the track)
            # is a gap in that reference, not a change of reference.
            ref_of = lambda r: (ups[(r[0] + r[1] - 1) // 2], downs[(r[0] + r[1] - 1) // 2])
            q = 1
            while q < len(runs) - 1:
                if ref_of(runs[q - 1]) == ref_of(runs[q + 1]) != ref_of(runs[q]) and \
                        (edge[runs[q][1]] - edge[runs[q][0]]) * t.length < self.slot_length:
                    keep = ref_of(runs[q - 1])
                    ups[runs[q][0]:runs[q][1]], downs[runs[q][0]:runs[q][1]] = keep
                    runs[q - 1][1] = runs[q + 1][1]
                    del runs[q:q + 2]
                else:
                    q += 1
            for a, b in runs:
                c = (a + b - 1) // 2
                up = copper[ups[c]] if ups[c] >= 0 else None
                down = copper[downs[c]] if downs[c] >= 0 else None
                fa, fb = edge[a], edge[b]
                length = float((fb - fa) * t.length)
                fm = 0.5 * (fa + fb)
                mid = (t.x0 + fm * (t.x1 - t.x0), t.y0 + fm * (t.y1 - t.y0))
                if up is None and down is None:
                    segments.append(SegmentZ(t.net, t.layer, t.width, length, "none", np.nan, np.nan,
                                             False, *mid))
                    continue
                tl = self._solve(t.layer, t.width, up, down)
                miss = np.zeros(b - a, bool)
                for r in (up, down):
                    if r is not None:
                        miss |= local[r][ii[a:b], jj[a:b]] < 0.5
                gap_len = float(miss.mean() * length) if miss.any() else 0.0
                kind = "stripline" if (up and down) else "microstrip"
                segments.append(SegmentZ(t.net, t.layer, t.width, length, kind, tl.z0, tl.eps_eff,
                                         gap_len > 0, *mid, gap_len=gap_len, refs=(up, down)))

        nets = {}
        c0 = 299792458.0
        for s in segments:
            nets.setdefault(s.net, []).append(s)
        out = {}
        for net, segs in nets.items():
            ref = [s for s in segs if s.kind != "none"]
            total = sum(s.length for s in segs)
            if ref:
                lens = np.array([s.length for s in ref])
                z = np.array([s.z0 for s in ref])
                delay = float(np.sum(lens * np.sqrt([s.eps_eff for s in ref])) / c0)
                zmin, zmax, zmean = float(z.min()), float(z.max()), float(np.sum(z * lens) / lens.sum())
            else:
                zmin = zmax = zmean = np.nan
                delay = 0.0
            main = max(ref, key=lambda q: q.length) if ref else None
            out[net] = NetZ(net, total, zmin, zmax, zmean, delay,
                            sum(s.length for s in segs if s.kind == "none"),
                            sum(s.gap_len for s in segs),
                            sorted({s.layer for s in segs}), sorted({round(s.width, 7) for s in segs}),
                            geometry=(main.layer, main.width, None, main.refs) if main else None)
        self._pairs(out, nets, cover, grid, copper)
        if not segments:
            warnings.append("no track segments matched")
        return ZScanResult(out, segments, len(self._cache), warnings)

    def _pairs(self, out, nets, cover, grid, copper):
        """Differential impedance of nets named like a pair (xxx_P / xxx_N)."""
        stems = {}
        for net in out:
            m = _PAIR.match(net)
            if m:
                pol = "p" if m.group(2).upper() in ("P", "+", "DP") else "n"
                stems.setdefault(m.group(1), {})[pol] = net
        for stem, d in stems.items():
            if len(d) != 2:
                continue
            a, b = nets[d["p"]], nets[d["n"]]
            best = None
            for s in sorted(a, key=lambda q: -q.length)[:6]:
                if s.kind == "none":
                    continue
                cands = [q for q in self.layout.tracks if q.net == d["n"] and q.layer == s.layer and q.length > 0]
                if not cands:
                    continue
                dist = []                                    # from the middle of this run to the partner's copper
                for q in cands:
                    dx, dy = q.x1 - q.x0, q.y1 - q.y0
                    u = min(1.0, max(0.0, ((s.x - q.x0) * dx + (s.y - q.y0) * dy) / (dx * dx + dy * dy)))
                    dist.append(np.hypot(q.x0 + u * dx - s.x, q.y0 + u * dy - s.y))
                j = int(np.argmin(dist))
                gap = dist[j] - 0.5 * (s.width + cands[j].width)
                if gap > 0 and gap < 6 * s.width and (best is None or s.length > best[0].length):
                    best = (s, gap)
            if best is None:
                continue
            s, gap = best
            k = copper.index(s.layer)

            def find(step):
                j = k + step
                while 0 <= j < len(copper):
                    i, jj = grid.cell(s.x, s.y)
                    if cover[copper[j]][i, jj] >= self.plane_fraction:
                        return copper[j]
                    j += step
                return None

            tl = self._solve(s.layer, s.width, find(-1), find(+1), gap=round(gap, 6))
            zd = float(tl.pair()["z_diff"])
            for pol, other in (("p", "n"), ("n", "p")):
                out[d[pol]].z_diff = zd
                out[d[pol]].partner = d[other]
                out[d[pol]].geometry = (s.layer, s.width, round(gap, 6), s.refs)

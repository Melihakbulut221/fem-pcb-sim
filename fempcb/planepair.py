"""Power-plane impedance: a power shape over a ground plane as a 2-D cavity.

Between two close planes the field does not vary across the gap, so the
voltage obeys a two-dimensional Helmholtz equation

    div( grad V / (j w L_s) ) - j w C_s V = -J

with the sheet inductance ``L_s = mu0 d`` (plus the surface impedance of the
two copper faces) and the sheet capacitance ``C_s = eps (1 - j tan d) / d``.
It is solved with the same triangle elements as the rest of the package, on
the real outline of the shape.  Decoupling capacitors are series R-L-C
branches to ground at their position.  The result is the impedance a part
sees looking into its supply pins, with the plane resonances and the
anti-resonances between capacitors and plane.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

from . import fem
from .layout.raster import Grid, raster_layer
from .mesh import tensor_mesh

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
_GROUND = re.compile(r"^(GND\w*|AGND|DGND|PGND|VSS\w*|0V)$", re.I)
_CAP = re.compile(r"^\s*(\d+(?:[.,]\d+)?)\s*([pnuµmk]?)(\d*)\s*f?", re.I)


def parse_capacitance(text):
    """``"100n"``, ``"0.1uF"``, ``"4u7"``, ``"22 pF"`` -> farads (None if
    the text is not a capacitance)."""
    if not text:
        return None
    m = _CAP.match(str(text))
    if not m or not m.group(2):
        return None
    mult = {"p": 1e-12, "n": 1e-9, "u": 1e-6, "µ": 1e-6, "m": 1e-3}.get(m.group(2).lower())
    if mult is None:
        return None
    num = m.group(1).replace(",", ".")
    if m.group(3):                          # 4u7 style
        num = f"{num}.{m.group(3)}"
    return float(num) * mult


@dataclass
class Decap:
    name: str
    x: float
    y: float
    c: float
    esr: float
    esl: float
    mount: str = ""          # how the loop inductance was found

    @property
    def srf(self):
        return 1.0 / (2 * np.pi * np.sqrt(self.esl * self.c))


@dataclass
class PlaneZResult:
    net: str
    freqs: np.ndarray = field(repr=False)
    z: dict = field(repr=False)             # port name -> complex array
    c_plane: float = 0.0
    area: float = 0.0
    separation: float = 0.0
    eps_r: float = 0.0
    layers: tuple = ()
    decaps: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    suggested: dict = field(default_factory=dict)      # port -> DecapSuggestion, when a target is missed

    def peak(self, port=None, f_max=None, f_min=None):
        """(|Z| max, frequency) of a port inside a band."""
        port = port or next(iter(self.z))
        sel = np.ones(len(self.freqs), bool)
        if f_max:
            sel &= self.freqs <= f_max
        if f_min:
            sel &= self.freqs >= f_min
        mag = np.abs(self.z[port])[sel]
        k = int(np.argmax(mag))
        return float(mag[k]), float(self.freqs[sel][k])

    def resonances(self, port=None):
        """Frequencies of the local maxima of |Z| (anti-resonances)."""
        port = port or next(iter(self.z))
        mag = np.abs(self.z[port])
        k = np.flatnonzero((mag[1:-1] > mag[:-2]) & (mag[1:-1] > mag[2:])) + 1
        return [(float(self.freqs[i]), float(mag[i])) for i in k]

    def summary(self):
        out = [f"net {self.net}: {self.layers[0]} over {self.layers[1]}, {self.area * 1e4:.2f} cm2, "
               f"{self.separation * 1e6:.0f} um apart (er {self.eps_r:.2f}): plane capacitance "
               f"{self.c_plane * 1e9:.2f} nF, {len(self.decaps)} decoupling capacitors"]
        for port in self.z:
            zmax, f = self.peak(port)
            out.append(f"  port {port}: |Z| peaks at {zmax * 1e3:.1f} mohm, {f / 1e6:.3g} MHz")
            for fr, zr in self.resonances(port)[:6]:
                out.append(f"    anti-resonance {fr / 1e6:9.3f} MHz  {zr * 1e3:9.1f} mohm")
        out += [f"  warning: {w}" for w in self.warnings]
        return "\n".join(out)


#: capacitor values tried when a plane misses its target
SUGGEST_VALUES = (1e-9, 2.2e-9, 4.7e-9, 10e-9, 22e-9, 47e-9, 100e-9, 220e-9, 470e-9, 1e-6, 2.2e-6, 4.7e-6, 10e-6,
                  22e-6, 47e-6, 100e-6)


def typical_esr(c):
    """Rough series resistance of a ceramic capacitor of value ``c``."""
    return float(np.clip(0.03 * (c / 100e-9) ** -0.3, 0.005, 0.5))


@dataclass
class DecapSuggestion:
    port: str
    added: list                  # [(farads, count), ...] largest value first
    z_before: float              # worst |Z| in the band, ohm
    z_after: float
    f_after: float               # where the worst point is afterwards
    met: bool
    esl: float
    z: np.ndarray = field(repr=False, default=None)      # complex impedance with the capacitors added

    @property
    def count(self):
        return sum(n for _, n in self.added)

    def text(self):
        def val(c):
            for unit, m in (("uF", 1e-6), ("nF", 1e-9), ("pF", 1e-12)):
                if c >= m * 0.999:
                    return f"{c / m:g} {unit}"
        parts = ", ".join(f"{n} x {val(c)}" for c, n in self.added)
        if self.met:
            return (f"{parts} beside {self.port} would bring it to {self.z_after * 1e3:.0f} mohm "
                    f"(each with {self.esl * 1e9:.2g} nH of loop, at the pins: every millimetre "
                    "away adds plane inductance, so place them first and run again)")
        return (f"not met with {self.count} more capacitors of {self.esl * 1e9:.2g} nH loop each "
                f"(best {self.z_after * 1e3:.0f} mohm at {self.f_after / 1e6:.3g} MHz with {parts}): "
                "the mounting inductance or the plane spacing has to come down")


def suggest_decaps(result, port, target, f_min=None, f_max=None, esl=0.8e-9, max_caps=12, values=SUGGEST_VALUES):
    """Capacitors to add beside ``port`` so that its impedance stays under
    ``target`` (ohm) between ``f_min`` and ``f_max``.

    Greedy: at every step the value that lowers the worst point of the band
    most is added, anti-resonances with what is already there included.  The
    capacitors are taken to sit at the port, each with a loop inductance
    ``esl`` and a typical series resistance for its value.
    """
    f = result.freqs
    band = np.ones(len(f), bool)
    if f_min:
        band &= f >= f_min
    if f_max:
        band &= f <= f_max
    w = 2 * np.pi * f
    y = 1.0 / result.z[port]
    cand = {c: 1.0 / (typical_esr(c) + 1j * w * esl + 1.0 / (1j * w * c)) for c in values}
    before = float(np.abs(1 / y)[band].max())
    added = {}
    worst = before
    while worst > target and sum(added.values()) < max_caps:
        best = min(cand, key=lambda c: np.abs(1 / (y + cand[c]))[band].max())
        new = float(np.abs(1 / (y + cand[best]))[band].max())
        if new >= worst * 0.999:                         # nothing helps any more
            break
        y = y + cand[best]
        added[best] = added.get(best, 0) + 1
        worst = new
    mag = np.abs(1 / y)
    k = int(np.argmax(np.where(band, mag, 0)))
    return DecapSuggestion(port, sorted(added.items(), reverse=True), before, float(mag[k]), float(f[k]),
                           bool(worst <= target), esl, 1 / y)


class PlaneCavity:
    """A plane pair given directly by its mesh (see :meth:`rectangle`)."""

    def __init__(self, mesh, separation, eps_r=4.3, tand=0.02, sigma=5.8e7, net="plane",
                 layers=("power", "ground")):
        self.mesh = mesh
        self.d = float(separation)
        self.eps_r, self.tand, self.sigma = float(eps_r), float(tand), float(sigma)
        self.net, self.layers = net, layers
        self.ports = {}
        self.decaps = []
        self.warnings = []
        self._K = fem.stiffness(mesh, np.ones(mesh.n_tris)).tocsc()
        self._M = fem.mass(mesh, np.ones(mesh.n_tris)).tocsc()
        self.area = float(mesh.area.sum())

    @classmethod
    def rectangle(cls, a, b, separation, eps_r=4.3, tand=0.02, h=None, **kw):
        h = h or min(a, b) / 40.0
        x = np.linspace(0, a, int(round(a / h)) + 1)
        y = np.linspace(0, b, int(round(b / h)) + 1)
        mesh, _ = tensor_mesh(x, y)
        return cls(mesh, separation, eps_r, tand, **kw)

    @property
    def c_plane(self):
        return EPS0 * self.eps_r * self.area / self.d

    def _nodes_near(self, x, y, radius):
        d2 = (self.mesh.nodes[:, 0] - x) ** 2 + (self.mesh.nodes[:, 1] - y) ** 2
        near = np.flatnonzero(d2 <= radius**2)
        return near if len(near) else np.array([int(np.argmin(d2))])

    def add_port(self, name, x, y, radius=0.0):
        """Observation port: 1 A is injected over the nodes within ``radius``."""
        self.ports[name] = self._nodes_near(x, y, radius)
        return self

    def add_decap(self, x, y, c, esr=0.015, esl=0.8e-9, name=None):
        """Capacitor with its series resistance and total loop inductance
        (part plus pads and vias down to the planes)."""
        self.decaps.append(Decap(name or f"C{len(self.decaps) + 1}", float(x), float(y), float(c),
                                 float(esr), float(esl)))
        return self

    def solve(self, freqs):
        if not self.ports:
            raise ValueError("add at least one port")
        freqs = np.asarray(freqs, dtype=float)
        n = self.mesh.n_nodes
        names = list(self.ports)
        rhs = np.zeros((n, len(names)))
        for k, name in enumerate(names):
            nodes = self.ports[name]
            rhs[nodes, k] = 1.0 / len(nodes)
        cap_nodes = [int(self._nodes_near(c.x, c.y, 0.0)[0]) for c in self.decaps]
        z = {name: np.zeros(len(freqs), complex) for name in names}
        for i, f in enumerate(freqs):
            w = 2 * np.pi * f
            zs = (1 + 1j) * np.sqrt(w * MU0 / (2 * self.sigma))           # one copper face
            y_l = 1.0 / (1j * w * MU0 * self.d + 2 * zs)
            y_c = 1j * w * EPS0 * self.eps_r * (1 - 1j * self.tand) / self.d
            A = y_l * self._K + y_c * self._M
            if self.decaps:
                yd = np.zeros(n, complex)
                for nd, c in zip(cap_nodes, self.decaps):
                    yd[nd] += 1.0 / (c.esr + 1j * w * c.esl + 1.0 / (1j * w * c.c))
                A = A + sp.diags(yd)
            v = fem.factor(A).solve(rhs.astype(complex))
            for k, name in enumerate(names):
                z[name][i] = v[self.ports[name], k].mean()
        return PlaneZResult(self.net, freqs, z, self.c_plane, self.area, self.d, self.eps_r, self.layers,
                            list(self.decaps), list(self.warnings))


def _stack_between(layout, a, b):
    names = [l.name if l.kind == "copper" else None for l in layout.stackup]
    i, j = sorted((names.index(a), names.index(b)))
    return layout.stackup[i + 1:j]


def ground_net(layout):
    """The ground net: named like one, with the most copper pours."""
    stats = layout.net_stats()
    cands = [(s["polygons"] + 0.01 * s["pads"], n) for n, s in stats.items() if _GROUND.match(n)]
    if not cands:
        raise ValueError("no ground net found (name it with ground=...)")
    return max(cands)[1]


MU0 = 4e-7 * np.pi


def mount_inductance(layout, pad_net, pad_gnd, layer, glayer, plane_below=None):
    """Loop inductance of a two-pad capacitor as it is mounted.

    Three pieces in series: the body over the nearest plane, the copper from
    each pad to its via, and the pair of vias down to the plane pair
    (``layer`` carries the net, ``glayer`` the ground).  Returns henries and
    a short description, or ``(None, reason)`` when a pad has no via to its
    plane.
    """
    z = layout.layer_z()
    copper = layout.copper_layers
    cap_layer = next((l for l in pad_net.layers if l in copper), None)
    if cap_layer is None:
        return None, "pad on no copper layer"
    zc = z[cap_layer]
    below = plane_below if plane_below in z and plane_below != cap_layer else None
    h1 = abs(z[below] - zc) if below else min((abs(z[l] - zc) for l in (layer, glayer) if l != cap_layer),
                                              default=0.2e-3)
    h1 = max(h1, 20e-6)
    pitch = float(np.hypot(pad_net.x - pad_gnd.x, pad_net.y - pad_gnd.y))
    body_w = max(min(pad_net.w, pad_net.h) if abs(pad_net.w - pad_net.h) < 1e-9 else max(pad_net.w, pad_net.h), 0.2e-3)
    total = MU0 * (h1 + 0.15e-3) * pitch / body_w            # the part itself, half its height above the pads
    parts = [f"body {total * 1e9:.2f}"]
    found = []
    for pad, target in ((pad_net, layer), (pad_gnd, glayer)):
        if target in pad.layers or (pad.drill > 0):
            found.append((pad.x, pad.y, max(pad.drill, 0.3e-3), abs(z[target] - zc) if pad.drill > 0 else 0.0))
            continue
        best = None
        for v in layout.vias:
            if v.net != pad.net:
                continue
            span = layout.layers_between(*v.layers)
            if cap_layer in span and target in span:
                d = float(np.hypot(v.x - pad.x, v.y - pad.y))
                if best is None or d < best[0]:
                    best = (d, v)
        if best is None:
            return None, f"no via from the {pad.net} pad to {target}"
        d, v = best
        run = max(0.0, d - 0.5 * min(pad.w, pad.h))
        w = max(min(pad.w, pad.h), 0.15e-3)
        l_tr = MU0 * h1 * run / (w + h1)
        total += l_tr
        if run > 0:
            parts.append(f"{run * 1e3:.1f} mm to the {pad.net} via {l_tr * 1e9:.2f}")
        found.append((v.x, v.y, max(v.drill, 0.5 * v.size, 0.1e-3), abs(z[target] - zc)))
    (xa, ya, da, ha), (xb, yb, db, hb) = found
    single = min(ha, hb) <= 0                                 # one pad sits on its plane already
    depth = max(ha, hb) if single else min(ha, hb)
    if depth > 0:
        s = max(float(np.hypot(xa - xb, ya - yb)), 1.05 * 0.5 * (da + db))
        l_v = MU0 * depth / np.pi * np.arccosh(s / (0.5 * (da + db))) * (0.5 if single else 1.0)
        total += l_v
        parts.append((f"one via {depth * 1e3:.2f} mm deep" if single else
                      f"vias {s * 1e3:.1f} mm apart, {depth * 1e3:.2f} mm deep") + f" {l_v * 1e9:.2f}")
    return float(min(max(total, 0.1e-9), 20e-9)), " + ".join(parts) + " nH"


def plane_pair(layout, net, ground=None, pitch=None, max_cells=5000, default_esr=0.015,
               default_esl=None, decap_values=None):
    """Build the cavity of ``net`` over the ground plane next to it, with the
    capacitors found between the two nets.

    The layer pair with the largest capacitance is used.  Capacitor values
    are read from the component values (``"100n"``, ``"4u7"``); override or
    complete them with ``decap_values = {"C12": 1e-6}``.  With
    ``default_esl=None`` the loop inductance of each capacitor is worked out
    from how it is mounted (:func:`mount_inductance`); a number is used for
    all of them instead.
    """
    ground = ground or ground_net(layout)
    if net not in layout.nets:
        raise KeyError(f"net {net!r} is not in the layout")
    x0, y0, x1, y1 = layout.bbox
    if pitch is None:
        pitch = max(0.2e-3, np.sqrt((x1 - x0) * (y1 - y0) / (4 * max_cells)))
    copper = layout.copper_layers
    best = None
    while True:
        grid = Grid.for_layout(layout, pitch)
        fills = {}

        def fill(name, n):
            if (name, n) not in fills:
                fills[(name, n)] = raster_layer(layout, name, grid, n) > 0.5
            return fills[(name, n)]
        for k, name in enumerate(copper):
            for j in (k - 1, k + 1):
                if not 0 <= j < len(copper):
                    continue
                both = fill(name, net) & fill(copper[j], ground)
                if not both.any():
                    continue
                between = _stack_between(layout, name, copper[j])
                d = sum(l.thickness for l in between if l.kind != "copper")
                if d <= 0:
                    continue
                score = both.sum() / d
                if best is None or score > best[0]:
                    best = (score, name, copper[j], both, d, between)
        if best is None:
            raise ValueError(f"net {net!r} has no copper facing {ground!r} on an adjacent layer")
        if best[3].sum() <= max_cells:
            break
        pitch *= np.sqrt(best[3].sum() / max_cells) * 1.02
        best = None
    _, layer, glayer, both, d, between = best
    diel = [l for l in between if l.kind != "copper"]
    eps = d / sum(l.thickness / l.eps_r for l in diel)
    tand = sum(l.thickness * l.tand for l in diel) / d
    mesh, _ = tensor_mesh(grid.xn, grid.yn, both)
    cav = PlaneCavity(mesh, d, eps, tand, net=net, layers=(layer, glayer))
    cav.grid = grid
    cav.mask = both

    values = dict(decap_values or {})
    missing, unmounted = [], []
    for ref, comp in layout.components.items():
        pads_net = [p for p in comp.pads if p.net == net]
        pads_gnd = [p for p in comp.pads if p.net == ground]
        if not pads_net or not pads_gnd or len(comp.pads) != 2:
            continue
        c = values.get(ref)
        if isinstance(c, str):
            c = parse_capacitance(c)
        if c is None:
            c = parse_capacitance(comp.value)
        if c is None:
            if ref.upper().startswith("C"):
                missing.append(ref)
            continue
        p = pads_net[0]
        if default_esl is not None:
            cav.add_decap(p.x, p.y, c, default_esr, default_esl, name=ref)
            cav.decaps[-1].mount = "given"
            continue
        i, j = grid.cell(p.x, p.y)
        cap_layer = next((l for l in p.layers if l in copper), copper[0])
        k = copper.index(cap_layer)
        order = [copper[q] for step in (1, -1) for q in ([k + step] if 0 <= k + step < len(copper) else [])]
        below = next((l for l in order if fill(l, ground)[i, j] or fill(l, net)[i, j]), None)
        ind, how = mount_inductance(layout, p, pads_gnd[0], layer, glayer, below)
        if ind is None:
            unmounted.append(ref)
            ind, how = 3e-9, how + ": 3 nH assumed"
        cav.add_decap(p.x, p.y, c, default_esr, ind, name=ref)
        cav.decaps[-1].mount = how
    if missing:
        cav.warnings.append(f"{len(missing)} capacitors on the net have no readable value and are left out "
                            f"({', '.join(missing[:6])}{', ...' if len(missing) > 6 else ''})")
    if unmounted:
        cav.warnings.append(f"{len(unmounted)} capacitors have a pad with no via to its plane "
                            f"({', '.join(unmounted[:6])}{', ...' if len(unmounted) > 6 else ''}): they reach it "
                            "through surface copper only, and 3 nH is assumed for each")
    if both.sum() * pitch**2 < 1e-4:
        raise ValueError(f"net {net!r} has only {both.sum() * pitch**2 * 1e4:.2f} cm2 of copper facing {ground!r}: "
                         "it is routed rather than poured, and the plane-pair model does not apply")
    return cav


def port_at(cav, layout, spec):
    """Add a port at the pads named by ``spec`` (``"U1"`` or ``"U1.3"``)."""
    pads = layout.find_pads(spec, cav.net)
    x = float(np.mean([p.x for p in pads]))
    y = float(np.mean([p.y for p in pads]))
    cav.add_port(spec, x, y, radius=0.0)
    return cav

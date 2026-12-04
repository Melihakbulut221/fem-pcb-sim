"""Design helpers on the stackup of a real board: the track width that gives
a target impedance, and the impedance spread that manufacturing tolerances
produce.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field, replace

import numpy as np

from .zscan import build_xsection

#: 3-sigma manufacturing tolerances used when none are given.
DEFAULT_TOLERANCES = {
    "width_um": 20.0,          # etch, absolute, on the track width
    "height_percent": 10.0,    # dielectric thickness to the reference planes
    "eps_percent": 5.0,        # relative permittivity
    "copper_percent": 15.0,    # finished copper thickness
}


def reference_layers(layout, layer):
    """Copper layers next to ``layer`` (above, below) that a track on it
    would see as reference planes if they are poured."""
    cu = layout.copper_layers
    if layer not in cu:
        raise ValueError(f"layer {layer!r} is not a copper layer of the board ({', '.join(cu)})")
    k = cu.index(layer)
    return (cu[k - 1] if k > 0 else None, cu[k + 1] if k + 1 < len(cu) else None)


def _impedance(layout, layer, width, gap, refs, refine):
    xs = build_xsection(layout, layer, width, refs[0], refs[1], n=1 if gap is None else 2, gap=gap)
    tl = xs.solve(refine=refine)
    return float(tl.pair()["z_diff"]) if gap is not None else float(tl.z0)


def impedance_on_layer(layout, layer, width, gap=None, refs=None, refine=0.7):
    """Z0 of a track (or Zdiff of a pair with ``gap``) on a layer of the
    board's own stackup."""
    return _impedance(layout, layer, width, gap, refs or reference_layers(layout, layer), refine)


def width_for_impedance(layout, layer, target, gap=None, refs=None, refine=0.7, w_min=50e-6,
                        w_max=5e-3, tol=0.002):
    """Track width on ``layer`` for a target impedance: single-ended ``Z0``,
    or differential when ``gap`` (edge to edge) is given.

    Returns ``(width, impedance)``.  Raises ``ValueError`` when the target
    cannot be met between ``w_min`` and ``w_max``.
    """
    refs = refs or reference_layers(layout, layer)

    def f(w):
        return _impedance(layout, layer, w, gap, refs, refine) - target
    lo, hi = w_min, w_max
    flo, fhi = f(lo), f(hi)
    if flo < 0:
        raise ValueError(f"even a {lo * 1e6:.0f} um track is only {flo + target:.1f} ohm on {layer}: "
                         "the target needs a thicker dielectric")
    if fhi > 0:
        raise ValueError(f"even a {hi * 1e3:.1f} mm track is {fhi + target:.1f} ohm on {layer}")
    w = lo
    for _ in range(40):                         # impedance is close to linear in log(width)
        w = np.exp(np.log(lo) + (np.log(hi) - np.log(lo)) * flo / (flo - fhi))
        w = min(max(w, lo * 1.02), hi / 1.02)
        fw = f(w)
        if abs(fw) < tol * target:
            return float(w), fw + target
        if fw > 0:
            lo, flo = w, fw
        else:
            hi, fhi = w, fw
    return float(w), fw + target


@dataclass
class ToleranceResult:
    layer: str
    width: float
    gap: float
    nominal: float
    mean: float
    sigma: float
    p_low: float                 # 0.135 percentile (-3 sigma equivalent)
    p_high: float                # 99.865 percentile
    sensitivity: dict            # parameter -> ohm change at +3 sigma of it alone
    samples: np.ndarray = field(repr=False, default=None)
    target: float = None
    tolerance_percent: float = None
    yield_fraction: float = None

    def summary(self):
        kind = "Zdiff" if self.gap is not None else "Z0"
        out = [f"{kind} on {self.layer}, width {self.width * 1e6:.0f} um"
               + (f", gap {self.gap * 1e6:.0f} um" if self.gap is not None else "")
               + f": nominal {self.nominal:.2f} ohm",
               f"  with tolerances: mean {self.mean:.2f} ohm, sigma {self.sigma:.2f} ohm, "
               f"3-sigma range {self.p_low:.1f} .. {self.p_high:.1f} ohm"]
        for k, v in sorted(self.sensitivity.items(), key=lambda q: -abs(q[1])):
            out.append(f"  {k:<16} at its +3 sigma limit: {v:+.2f} ohm")
        if self.yield_fraction is not None:
            out.append(f"  inside {self.target:g} ohm +/- {self.tolerance_percent:g} %: "
                       f"{100 * self.yield_fraction:.2f} % of boards")
        return "\n".join(out)


def _perturbed(layout, layer, refs, height=1.0, eps=1.0, copper=1.0):
    """Shallow copy of the layout with a scaled stackup around ``layer``."""
    lay = copy.copy(layout)
    stack = []
    for l in layout.stackup:
        if l.kind == "copper":
            stack.append(replace(l, thickness=l.thickness * copper) if l.name == layer else l)
        else:
            stack.append(replace(l, thickness=l.thickness * height, eps_r=l.eps_r * eps))
    lay.stackup = stack
    return lay


def tolerance_analysis(layout, layer, width, gap=None, refs=None, tolerances=None, target=None,
                       tolerance_percent=10.0, samples=20000, refine=0.7, seed=1):
    """Spread of the impedance of a track under manufacturing tolerances.

    The field solver is run at the nominal point and at the +/-3 sigma limit
    of each parameter; a quadratic response in each parameter is then
    sampled ``samples`` times with normally distributed errors.  The etch
    error is applied to the width at constant pitch, so a narrower pair also
    has a wider gap.
    """
    tol = dict(DEFAULT_TOLERANCES)
    tol.update(tolerances or {})
    refs = refs or reference_layers(layout, layer)

    def z(dw=0.0, **scale):
        lay = _perturbed(layout, layer, refs, **scale) if scale else layout
        g = None if gap is None else gap - dw
        return _impedance(lay, layer, width + dw, g, refs, refine)

    z0 = z()
    params = {
        "track width": (lambda s: z(dw=s * tol["width_um"] * 1e-6)),
        "dielectric height": (lambda s: z(height=1 + s * tol["height_percent"] / 100)),
        "permittivity": (lambda s: z(eps=1 + s * tol["eps_percent"] / 100)),
        "copper thickness": (lambda s: z(copper=1 + s * tol["copper_percent"] / 100)),
    }
    rng = np.random.default_rng(seed)
    total = np.full(samples, z0)
    sens = {}
    for name, fn in params.items():
        zp, zm = fn(+1.0), fn(-1.0)
        a = 0.5 * (zp - zm)                   # response z0 + a s + b s^2, s in units of 3 sigma
        b = 0.5 * (zp + zm) - z0
        s = rng.normal(0.0, 1.0 / 3.0, samples)
        total += a * s + b * s * s
        sens[name] = zp - z0
    res = ToleranceResult(layer, width, gap, z0, float(total.mean()), float(total.std()),
                          float(np.percentile(total, 0.135)), float(np.percentile(total, 99.865)),
                          sens, total)
    if target is not None:
        lo, hi = target * (1 - tolerance_percent / 100), target * (1 + tolerance_percent / 100)
        res.target, res.tolerance_percent = target, tolerance_percent
        res.yield_fraction = float(np.mean((total >= lo) & (total <= hi)))
    return res


def min_width_for_current(current, thickness, rise=10.0, internal=False):
    """Narrowest track for a current and temperature rise by the IPC-2221
    chart formula (conservative: no planes, no neighbours)."""
    k = 0.024 if internal else 0.048
    area_mil2 = (current / (k * rise**0.44)) ** (1 / 0.725)
    return area_mil2 * (25.4e-6) ** 2 / thickness
